# AGENTS.md — how an AI agent works on this repo

This engine is built to be developed *by* agents. You never need to guess what the game is
doing: every piece of runtime state is queryable as JSON through `window.engine.call(...)`,
and the Chrome debug bridge exposes that to the shell and to MCP.

**Detailed, task-specific instructions live in [`.claude/`](.claude/README.md)** (skills under
`.claude/skills/*/SKILL.md`, a verifier subagent under `.claude/agents/`). Read its README first.

## The loop

```bash
node tools/dev.mjs watch            # build + serve http://localhost:8080 + rebuild/reload on change (keep running)
node tools/bridge.mjs launch        # Chrome with CDP on :9222, opens the game (separate profile)
node tools/bridge.mjs reload        # after a rebuild: reload, wait for engine-ready, prints warnings/errors
node tools/bridge.mjs call help     # list every engine + game command
node tools/bridge.mjs screenshot out.png
node tools/bridge.mjs check          # build check: reload, assets, z-fighting, engine errors (exit 1 = fail)
node tools/dev.mjs build --check     # build + check in one step (watch --check: after every rebuild)
node tools/dev.mjs build --release    # optimised build
node tools/bridge.mjs run games/demo/tests/smoke.txt   # scripted test run (input, step, expect, screenshot)
node tools/new-game.mjs ../my-game                     # new standalone game repo (see HANDOFF.md)
node tools/dev.mjs watch --game-dir ../my-game         # build/serve a game from another folder
```

Or use the MCP server (`.mcp.json` registers `wasmonly`): tools `launch_chrome`, `status`,
`engine_call`, `screenshot`, `reload`, `eval_js`.

`dev.mjs build` ends with one JSON line: `{"build":"ok"|"error", ...}`. Compiler errors are
normal `cargo` output above it.

## Verify behaviour, don't eyeball it

- **Deterministic stepping:** `call pause`, then `call step '{"n":120}'` runs exactly 120 fixed
  steps (1/60 s) synchronously. Assert with `call game_state` / `call entity '{"id":N}'`.
- **Input injection:** `call input '{"key":"KeyW","down":true}'` takes the same code path as a
  real keypress. Buttons: `{"button":0}`; mouse motion: `{"dx":10,"dy":0}`; UI buttons: `{"action":"reset"}`.
- **Logs:** `call logs '{"since":<seq>,"level":"warn"}'`. Every entry has `seq`, `step`, `t`, `level`. The ring
  buffer keeps the last 10000 entries; `limit` (default 100) returns the newest N matches, `omitted` counts the rest
  (ask again with a higher `limit`), `oldest` is the first seq still kept.
  Use `stats.log_seq` before an action and `since` after it to see only what the action caused.
- **Debug mode / session logs:** the user presses ` (German: ^) to record keys, mouse buttons and the
  camera pose (1/s) into `logs/debug-*.log` (JSON lines: `t`, `step`, `frame`, `kind`, ...). Read the newest
  file to see exactly what the user did. Toggle from the API with `call debug_mode '{"on":true}'`.
  In debug mode **Ctrl+click** on an object copies its identity (name#id, scene, local/absolute position, mesh,
  material, parent chain, `engine.call("entity", {id})`) to the clipboard and logs a `"kind":"pick"` line, so the
  user can paste exactly which object they mean. Same data from the API: `call inspect '{"x":640,"y":360}'`.
- **Errors:** Rust panics, WebGPU validation errors and WGSL compile errors (with line numbers)
  all land in the log at level `error` and in a red overlay (`#engine-error`). Startup failures
  set `window.engine.fatal`. A lost WebGPU device (driver reset, GPU process crash) turns every GPU call into a silent no-op (white canvas,
  `gpu_visible` 0, no timestamps, pipelines "build", no validation errors): it logs `WebGPU device lost (<reason>): ..`
  (error), sets `window.engine.device_lost`, reloads the page once (sessionStorage guard, 2 min) and then shows the
  overlay; failed GPU readbacks (`mapAsync`) log `GPU readback <kind> failed` once per kind. A render pipeline the *driver* cannot build (mobile Vulkan: `VK_ERROR_UNKNOWN`)
  is caught by error scopes (`debug::create_pipeline_guarded`): logged, shown in the overlay, and its draws are
  skipped so the rest of the frame still renders. To find the construct a device chokes on:
  `node tools/gpu-probe.mjs out.html`, open the page on the device: it compiles PBR/grass variants with parts
  stubbed out and reports each (page + POST `/__log`).
  For a driver that builds a pipeline but *runs* nothing: `node tools/draw-probe.mjs out.html`, open it on the device.
  It runs every engine entry point (real sources, zero bindings) plus ~36 single constructs in a fragment and a
  compute shader and judges each by readback (`ran` / `DROPPED` / `ERROR`); for every dropped entry it stubs the
  functions it reaches one at a time and names the one holding the construct. Results on the page and POSTed to
  `/__report` + `/__log` (kind `drawprobe`). `?only=<substring>`, `?micro=0`, `?engine=0`, `?bisect=0`,
  `?force_bisect=pbr:fs_main` (checks that every stub compiles).
  The micro tests also report the value they computed (`r=`) and compare it with desktop values baked in from
  `tools/draw-probe-ref.json` (`WRONG r=..`: the driver miscompiles instead of dropping), in fragment, compute and
  vertex stages (index from `vertex_index` / `instance_index`). Refresh the reference on a desktop GPU:
  `JSON.stringify(window.probeValues)` after a run.
  In the real game: `call frame_probe` (page URL `?frame_probe=1` adds the canvas pixel and arms it by itself after
  180 frames) echoes the Globals, one Instance record (`{slot}`) and the cull Params as the GPU reads them
  (runtime-indexed, constant-indexed, raw) and compares them word by word with the buffers, plus the centre pixel of
  the HDR target / canvas, a 16x9 grid of samples of each (`hdr_grid` / `canvas_grid`: rows of `rrggbb`, HDR as linear
  x 255 with `+` above 1, plus min/mean/max luminance: washed out vs empty vs fine) and that frame's cull counters:
  `last` of the next call, and log lines `frame probe: ..`
  / `frame probe result: {..}`. Test: `games/demo/tests/frameprobe.txt`.
  A draw the driver *silently drops* (no validation error, no device loss) is worse: PowerVR B-series (Android 10,
  Chrome 158.0.8127.42, from 2026-11-27) reads **0** wherever a shader indexes a `let`/`var`/`const` array, a
  **vector component** or a **matrix column** with a runtime value (`array<vec2f, 3>(..)[vertex_index]`, `v[k]`,
  `g.cascade_splits[k]`, `m[k]`; draw-probe `WRONG r=0` in every stage), so corner tables collapse and culling
  rejects everything: white canvas, `stats.render.triangles` 0, `gpu_visible` 0 (cull.wgsl did nothing),
  no errors. Arrays in uniform/storage buffers (`g.cascades[k]`, `instances[i]`) are fine. The engine's shaders avoid
  it (bit maths, `select()` chains, calls with constant indices, `comp3`/`comp4(v, k)` from `common.wgsl`);
  `node tools/shader-lint.mjs [paths]` finds all three (vectors and matrices only where the type is declared: parameters, struct fields,
  `let v = vec4f(..)` / `textureLoad(..)`) and `dev.mjs build` runs it over the engine shaders and the game's `.wgsl`
  files first (stage `shader-lint`).
- **A/B on a phone (no DevTools):** the page URL takes render settings and a few startup switches, so a
  slow device can be measured feature by feature through a tunnel with the game's debug log (`gpu_ms` per pass):
  `?render=shadows:false,fog_density:0` (or URL-encoded JSON) forces any `render` setting *every frame* (the game's
  own changes are overridden; log `render settings forced by the URL ..`; bad names: error, ignored);
  `?aniso=N` = `render {anisotropy}` (colour sampler, 1..16, default 8; a change rebuilds the material bind groups);
  `?pbr_lean=1` = `render {pbr_lean: true}`: the built-in PBR set compiled without parallax, studs, triplanar and the
  clear-coat / subsurface BRDF (override `LEAN`: less code and fewer registers; compiled asynchronously on first use,
  the full set draws until then; HDR path only; materials using them render plain). **Auto lean**
  (`render {pbr_auto_lean}`, default on): built-in materials that use none of those features draw with the lean set
  anyway (identical pixels), the others keep the full set (pipeline-set index 63, `RICH_SID`; so at most 62 surface
  shaders). The lean set is compiled asynchronously at startup, **specialised for the current settings**
  (pbr.wgsl overrides `SHADOW_PATH` = cascades / baked single tap / no shadow map from `shadows`, `shadow_mode`,
  `shadow_bake_taps`; `AMBIENT_SPEC` = `ambient_specular > 0`; `LIGHTS` = `render {pbr_lean_lights}`, default true,
  false drops the clustered-light loop from it: lean-set materials then ignore point/spot lights), so the code that
  cannot run is not compiled (registers). Identical pixels (screenshot diff 0 in cascade mode, within frame noise in
  baked / blob). A change of those settings rebuilds it (log `pbr_lean: settings changed (..)`, the full set draws
  meanwhile, `pipelines_pending` counts it, so `gpu_ab` measures the rebuilt set); `stats.render.lean` =
  `compiling|ready|failed: shadows .., lights .., ambient specular ..`. Test: `games/demo/tests/leanspec.txt`. PowerVR B-series, 2301x1080: opaque 193 -> 80 ms
  (the uber-shader's registers, not the unused code paths' work); a desktop GPU sees no difference. `render {debug_view: 5}` = base
  texture x colour only, no lighting (opaque cost without shading). `render {shade_skip: mask}` (measuring only) drops parts of the
  lit path to split that cost: 1 = tangent frame + normal map, 2 = clustered lights, 4 = sun GGX specular (Lambert
  only), 8 = sun shadow lookup, 16 = fog, 32 = hemisphere ambient (runtime branches: the work, not the register
  cost; test `games/demo/tests/shadeskip.txt`). Always, with identical pixels: the derivative tangent frame is built
  only for materials that read it (normal map, parallax, studs, triplanar, surface shader), and the froxel lookup of
  the clustered lights is skipped when no light is visible.
  **Without a reload:** `gpu_ab {start: true}` (game code `ctx.gpu_ab.start(&ctx.renderer, None)`, e.g. a pause-menu
  button) measures 14 variants one after another (baseline, debug_view 5, pbr_lean, anisotropy 1, no shadows, shadow dither, no fog /
  depth prepass / water SSR / refraction + caustics / particles / bloom + depth darkening, all cheap, baseline again
  as a drift check): waits for pipelines + `warm_ms` (1500), measures `measure_ms` (4000; median GPU frame, opaque,
  blend, post, shadow, frame interval), freezes the simulation meanwhile (`pause_sim`), shows a table on screen (HUD
  slot `gpu-ab`, Close button), logs `gpu A/B result: ..` and with debug mode on writes a `"kind":"gpu_ab"` line;
  every touched setting is restored. `{variants: [{name, settings}]}` for an own list, `{stop: true}`. Test:
  `games/demo/tests/gpuab.txt`. Plus `?msaa=1|4`, `?direct=1`, `?gpu_timing=0`. Radeon 780M, demo at
  2534x1414: opaque 3.25 ms, lean 2.82, aniso 1 3.07. Useful levers for the blend pass: `water_ssr`,
  `water_refraction`, `water_caustics`, `particles`; opaque: `shadows`, `shadow_cascades`, `fog_density`,
  `depth_prepass` (a tiler with hidden-surface removal may not need it), `ambient_specular`.
- **Z-fighting / flicker:** a screenshot cannot show flicker. Three layers:
  1. debug builds run the z-fighting test automatically after scene changes and log a warning
     (shows up in `bridge reload` / `check`); the first run checks everything within 80 m of the camera, later runs
     only the drawn entities that are new since the last run, against what their bounds touch (streamed chunks cost
     their own size); `zfight` -> `auto` (runs, incremental_runs, last_entities_checked, last_ms);
  2. `call zfight` — geometric test, names both entities, world point, screen position; must be `"pairs": 0`;
     `{center:[x,y,z], radius}` checks around a point (top-down cameras), `{entity: id|name|[..]}` only pairs
     involving those (a name matches every entity with it, children included), `{exclude}` leaves some out;
     render layers count: a pair is reported only when one camera (canvas or render texture) draws both layers,
     entities on layers no camera draws are skipped (`skipped["layer not drawn"]`); `set {id|name, layer}`;
     `{same_root: true}` skips pairs within one hierarchy (parts of one model); the `NoZCheck` component (entity and
     its children) opts out of every check (API `spawn {.., no_zcheck: true}`, `{.., parent: id|name}`);
  3. `node tools/bridge.mjs flicker --out heat.png` — screenshots with flipped draw order and shifted depth
     mapping (pixels stay put), returns flickering regions + entity + `depth_ties` partner; catches what the
     geometric test skips (water, displaced meshes). `check --flicker` includes it.
  Fix by offsetting one surface (height, inset) instead of relying on depth bias.
- **Scripted test runs:** `bridge run <file>` or `run --commands "key Space; step 30; expect game_state.state.jumps == 1"`
  executes a list (reload, pause, step N, frames N, wait ms, key/down/up/hold, mouse, click, action, screen,
  call, wait_for, expect, screenshot) and returns a pass/fail report per step plus new engine warnings; exit 1
  on failure. MCP: `run_script`. Syntax in the header of `tools/script.mjs`; example `games/demo/tests/smoke.txt`.
  Test scripts live in `games/<g>/tests/` (the watcher ignores that folder, so screenshots don't trigger reloads).
  `expect`/`wait_for` paths may carry command args with spaces: `expect zfight{"center": [0,0,0], "radius": 5}.pairs == 0`.
  Phone layouts: `viewport 390 844 3 touch` in a script emulates the page size, DPR and touch (CDP device metrics;
  `viewport off`, ends with the run). `#` comments: at the line start or ` # ` after a command (`#id` stays text).
- **Screens / scenes:** `call screens` = stack, history, scenes; `screens {switch|push|reset: name}`, `{pop:true}`.
  `call scenes` = entity count per scene, `{unload: name}`. `game_state` of a `ScreenStack` game is
  `{screen, stack, state}` (the top screen's `debug_state` is in `state`).
- **Localisation (`crate::i18n`, `ctx.i18n`):** string tables per locale + the player's language. Tables are JSON
  (`ctx.i18n.add_locale("de", include_str!("lang/de.json"))?` or fetched: `ctx.load_locale("fr", "assets/lang/fr.json")`);
  nested objects flatten to dotted keys (`{"menu": {"play": ".."}}` = `menu.play`), an object of CLDR plural categories
  with `other` is a plural entry (`{"one": "{n} coin", "other": "{n} coins"}`, `zero` wins at 0), `"@name": "Deutsch"`
  = display name. Lookup `ctx.i18n.t("menu.play")`, with placeholders `ctx.i18n.tf(key, &[("name", &hero)])` or the
  macro `engine::t!(ctx.i18n, "coins", n = 3, name = hero)` (`n` picks the plural form; `tn(key, n, &[..])`); chain:
  current locale -> its language (`de-at` -> `de`) -> default (`"en"`, `set_default`) -> the key itself; `{{`/`}}` =
  literal braces, unknown placeholders stay. Plural rules: one/other (en, de, ...), fr/pt (0 and 1 singular),
  ru/uk/pl/cs (few/many), none (ja, zh, ko, ...). Locale choice: URL `?lang=de` (testing, not stored) > stored choice
  (localStorage `wasmonly.locale`; per game: `ctx.i18n.set_storage_key("mygame.locale")` first thing in init) >
  default. `ctx.i18n.set_locale("de")?` stores it, sets `<html lang>`, and `ctx.i18n.changed()` is true for the next
  frame (also when a table of the current locale arrives or is replaced): rebuild HUD / menus / dialog then
  (`revision()` for lazy checks). Assets: `ctx.i18n.path("assets/voice/{locale}/x.mp3")` (no existence check),
  `paths(..)` = candidates in lookup order, `ctx.load_sound_localized(template)` loads the first that fetches (the
  default locale's file when the locale has none; log `sound ..: using fallback ..`; ids are per resolved path, so
  load again after a switch). AI API `locale` = current, source (url/stored/default/set), tables, `fell_back` (keys
  shown from another locale) and `unknown` (keys in no table) since the last switch; `{set}`, `{forget: true}`,
  `{t, args, n}`, `{missing: code}` (vs the default: `missing`, `extra`, `placeholder_mismatch`, `plural_mismatch`,
  `complete`; `missing: true` = every locale), `{add: code, table: {..}}` (live edit), `{sound: template}`.
  Demo: `games/demo/src/lang/{en,de}.json`, partial `assets/lang/fr.json`, language buttons on the title. Test:
  `games/demo/tests/i18n.txt`.
- **Save games:** `call save` lists slots (localStorage) + IndexedDB blob count; `{slot}` reads one (with
  version + time), `{op:"set", slot, data}`, `{op:"delete", slot}`, `{op:"blobs"}`.
- **Animation:** `call animation` lists animators; `{id}` = clips, playing clip + time, crossfade, deformers
  (skinned, joints, morph weights); `{id, play, fade?, speed?, looped?}`, `{id, morph, weight}`.
- **Particles:** `call particles` = emitters + live counts; `{preset, pos, burst?, layer?, seed?}` spawns one.
  Seeds come from `ctx.particle_rng`, never `ctx.rng`, so adding an emitter does not shift game rolls;
  `ctx.spawn_particles_seeded(.., seed)` fixes one. `ParticleEmitter::layer` = render layer (like
  `MeshRenderer::layer`: a battle camera without that bit does not draw it). `Splash` is a one-shot burst:
  `..preset(Splash)` with a `rate` also needs `one_shot: false`, or it despawns once the first drops die.
  Emitters on a layer no camera draws (canvas or render texture) are not simulated: they wait where they are. An
  overlay screen that pauses the screens below (`pauses_below`) still simulates its own scene's emitters; the AI
  API `pause` freezes those too (`step` steps everything). API `particles {preset, .., name}`, list filter `{name}`.
- **Bending vegetation:** `Material::bend` (0 = off; ~0.5..1.5) makes instances lean away from *pushers* in the vertex
  shader, growing with height above the instance origin (the mesh origin must be at its foot); GPU grass flattens
  around them too. Per frame: `ctx.renderer.set_pushers(&[(player_pos, 0.8), ..])` (max 16, world position + radius).
  Bend materials also sway in the wind (gusts phased by position, like the GPU grass) with the same wind as the grass:
  `renderer.grass_settings().wind = [dir_x, dir_z, strength]` (strength 0 = still; also when grass is off).
  No per-frame upload; shadows and culling bounds stay unbent; don't `batch_static` bendable props (the batch has one
  origin). API: `bend {pushers: [[x,y,z,r],..], material, bend, wind}`. Test: `games/demo/tests/vegetation.txt`.
- **Render textures:** `call render_texture` = size, camera, renders, export url; `{id, render:true}`, `{id, export:true}`.
- **Several cameras:** the canvas renders from the camera with `MainCamera` (`ctx.set_main_camera(e)`), else the first
  `Camera`; audio listener, streaming, terrain, ocean and debug tools follow it (`scene::main_camera(world)`). `call
  cameras` lists them; `camera {main: id|name}` switches, `{layers: mask}` sets the mask; `spawn {camera: true, pos,
  look_at, main}`. `stats.render.triangles` (drawn) and `candidate_triangles` count only the main camera's layers.
- **Open world:** `call world` = floating origin (`origin`, `shifts`), streaming layers (loaded cells, loads/unloads,
  build ms), entity + mesh counts; `{shift:[x,y,z]}`, `{origin_shift_distance}`, `{layer, radius, enabled, budget,
  budget_ms}` (`StreamLayer::budget` = cells per frame, `budget_ms` = stop after that much generator time, 0 = off).
  Game-side deferred work (chunk builds that need game data): `engine::jobs::JobQueue<T>` + `FrameBudget` (prelude):
  `let b = FrameBudget::new(2.0); while let Some(job) = self.queue.pop(&b) { self.build(ctx, job) }` (first item
  always runs; `push_front`, `retain`, `sort_by_key`; `stats()` JSON for `debug_state`). A static collider of a
  rebuilt chunk: `physics.remove_static(handle)` (the scene forgets it; `physics.world.remove_collider` would leave it
  in the scene's list); API `static_collider {pos, half}` / `{remove: [index, generation]}`.
  `call terrain` = size, chunks loaded/built/unloaded, height range; `{height_at:[x,z]}` (absolute), `{flatten|raise|paint}`.
  `call grass` (GPU grass settings, blade count), `call lights` (clustered lights; `{grid:{n}}` stress test),
  `call generate` (registered generators; `{name, params, seed, pos}` spawns one live), `call batch` (static batches,
  moving instances). Debug views: `render {debug_view:3}` = shadow cascades, `4` = lights per cluster.
  In big worlds use `zfight {radius: 150}` — a full check over ~1M triangles takes seconds.
- **Characters:** `call characters` = every character controller (pos, grounded, velocity, jumps, held jump,
  wish, blocked time, touching entities); `{id, pos}` places one. "stuck"/"jump blocked" warnings in the log
  name the blocking entity. Low edges and seams between boxes (where rapier's autostep does not trigger) are
  handled by a step-up retry (lift by `step_height`, move, drop straight down with a shape cast, so on stairs shallower
  than the capsule is wide it may rest on the next edge instead of sliding back); `step_ups` counts it. A landing more
  than `step_height` above the feet is refused. Step-up lab in the demo: `step_lab {height, steps, depth, radius,
  half_height, step_height, speed, lanes, start_spread}` + `step` + `characters` (stairs: `steps: 4, depth: 0.38`).
- **Collision detection:** after every fixed step the touching collider pairs (solid contacts, sensor overlaps,
  character-controller touches from a probe a few cm around the capsule) are diffed against the last step:
  `ctx.physics.collision_events()` (this frame; `CollisionEvent {a, b, started, sensor, step}`), `entered(e)` /
  `exited(e)` / `inside(trigger)` / `touching(e)` / `is_touching(a, b)`. No collider flags needed. Trigger zones:
  `ctx.spawn_trigger(name, half, t)` or `physics.add_trigger(world, e, collider)` (sensor on a kinematic body that
  follows the Transform; reports dynamic and kinematic bodies incl. characters, not static ground). Queries:
  `overlap_sphere`, `overlap_box`, `sphere_cast`, `raycast`. Kinematic obstacles (NPCs: `physics.add(world, npc,
  RigidBodyBuilder::kinematic_position_based(), capsule)`, root entity) block characters and push a standing
  character out sideways when they walk into it (`characters[].pushed`; one fixed step behind the obstacle).
  `cc.colliders` / log warnings also name static colliders without an entity ("static collider Cuboid at (x,y,z)").
  `raycast_excluding(origin, dir, max, &[hero])` / `sphere_cast_excluding` skip the caster's own collider (a ray from
  inside the capsule otherwise hits it at distance 0); API `raycast {.., exclude: id|name|[..]}`.
  AI API: `collisions {since?, entity?: id|name}` (events + `started`/`stopped` counts), `{touching}`, `{inside}`,
  `overlap {pos, radius | half}`, `trigger {pos, half, name}`, `spawn {.., body: "kinematic"}`.
  Test: `games/demo/tests/collisions.txt`.
- **LOD:** glTF primitives with ≥ 256 triangles get vertex-clustered LODs (first switch at 40x their radius, i.e.
  when the object is ~30 px in radius at 60° FOV and 1350 px height: close cameras never switch). For a close
  camera (top-down at ~16 m) set it once per game: `ctx.gltf_defaults.lod_distance = 0.2` before loading.
  Per load: `ctx.load_gltf_with(url, t, GltfOpts { auto_lod: false, .. })` or `lod_distance`; for all loads:
  `ctx.gltf_defaults`; globally: `render {lod_distance_scale: 2}` = every switch distance x2, **bigger = more
  detail** (phones/low quality < 1; the old name `lod_bias` is still accepted by the API, the Rust field is
  `settings.lod_distance_scale`). `stats.render.lod_levels` shows the mix.
- **Far view:** three tools, all on the same LOD distance scale.
  *Impostors* (`GltfOpts { impostor: true, impostor_distance: 60.0, impostor_views: 8, impostor_res: 128, .. }`):
  at the first instantiation the model is baked from `impostor_views` azimuths into an albedo + normal atlas
  (`crate::impostor`, `shaders/impostor.wgsl`); beyond `impostor_distance` x the model radius (x `lod_distance` x
  `lod_distance_scale`) every instance is one card (2 triangles, child entity `impostor` with `ImpostorCard`,
  `NoZCheck`) that turns around the model's up axis toward the camera, picks the nearest baked view and is lit
  with the baked normals (sun, shadows, fog, day/night); its shadow is the card turned toward the sun. The
  meshes stop there (`cull_beyond`; auto-LOD levels starting beyond it are dropped). Static models only.
  Limits: hard switch (no cross-fade), view snaps between azimuths, cylindrical (seen from high above the card is
  foreshortened). `Renderer::bake_impostor(name, &[(mesh, material, matrix)], views, res)` bakes anything.
  API `spawn {gltf, impostor: true, impostor_distance, impostor_views, impostor_res, lod_distance}`, `impostors`
  (baked atlases, `cards`, `showing`; `radius` is in model space: like every `Lod` distance the switch is
  divided by the instance's scale, so a model scaled x3 switches 3x farther). *HLOD* (`ctx.batch_static_with(root, cell, Some(Hlod { distance: 150.0,
  cluster: 0.75 }))`): besides the per-material batches every cell gets one mesh of all of them, vertex-clustered
  at `cluster` m with the material base colours baked into vertex colours, one material; beyond `distance` m the
  cell is that mesh (batches and HLOD share the cell's foot centre as origin, so they switch together). Textures
  are not baked; parts thinner than `cluster` vanish. API `batch {id, cell, hlod: {distance, cluster}}`, `batch`
  lists `hlods`. *View distance* (`render {view_distance: m, view_fade: 0.2}`): main-view geometry whose bounds
  lie beyond it is culled (GPU and CPU path; shadows unaffected) and every lit surface fades into the fog /
  horizon colour over the last `view_fade` of it, so a game can raise it on PC without a cliff. Empty LOD level:
  `renderer.empty_mesh()`. Tests: `games/demo/tests/farview.txt`, `hlod.txt`.
- **Input in tests:** keys/buttons held through the API (`input {key, down:true}`) survive window blur; only
  `down:false` or `release_all` releases them. Two agents at once: give each its own Chrome
  (`bridge launch --port 9223 --url http://localhost:8091/`, then `--port/--url` or `CDP_PORT`/`GAME_URL` on
  every command); `run`/`perf`/`check`/`flicker` bring their tab to the front (hidden tabs get no frames).
- **Smooth motion:** dynamic bodies and character controllers are drawn interpolated between their last two
  fixed-step poses (`crate::interp`, `call interpolation {on}`, opt out per entity with `NoInterpolation`). Check
  smoothness with `call trace '{"id":N,"frames":300}'` then `call trace` -> `speed_jitter_pct` (a few % = smooth),
  frames with 0 / 2+ steps. A high fps number can hide hitches: look at `perf` `frame_ms.max` / `missed_frames_pct`.
- **Anti-aliasing:** 4x MSAA by default; `engine::run_with(game, RenderConfig { msaa: 1 })` (or the page URL
  `?msaa=1|4`, for A/B without a rebuild) renders without MSAA and runs FXAA in the composite: far less bandwidth on
  integrated/mobile GPUs (Brickhollow at 2400x1350 on a Radeon 780M: 74 -> 97 fps uncapped). The log says
  `render config: 1x MSAA (FXAA)`. Graphics menu: `engine::set_msaa_pref(Some(1), reload)` stores the player's choice
  (localStorage, used at the next start over the game's `RenderConfig`; the URL still wins); the sample count is baked
  into pipelines and targets, so it applies on reload.
  `render {fxaa: false}` (`settings.fxaa`, default true, no effect with MSAA) drops FXAA at runtime: one scene sample
  per pixel (high-DPI phones: sharper small text). `render {bloom: false}` runs no bloom pass, skips the bloom tap in the
  composite and shrinks the bloom chain to a 1x1 placeholder (rebuilt when switched on). What stays is the composite
  itself (one HDR read + tonemap + write, ~0.3 ms/Mpx on a Radeon 780M): at 14 Mpx with `?msaa=1` post was 10.5 ms with
  FXAA + bloom, 6.7 FXAA only, 5.4 neither, 4.2 with depth darkening / flare / vignette / grain off too.
  `gpu_ms.post` = `bloom` (the chain) + `composite` (incl. the two half-resolution depth-darkening passes: `depth-lin`
  = linear depth from the multisampled depth buffer, `depth-dark` = the 8 ring taps per half-resolution texel; the
  composite upsamples the result depth-aware from 4 adjacent texels and reads no MSAA depth itself). What remains is
  mostly the first shader read of the 4x MSAA depth (~0.85 ms at 7.3 Mpx on a Radeon 780M, whatever reads it; not
  the format: depth32float costs the same). Zelda, 3839x1903, radius 30 px: darkening 1.9 -> ~1.5 ms.
  Measuring a light frame on an integrated GPU: it clocks down (Zelda town at 3839x1903, 4x MSAA: opaque 6.6 / composite
  3.2 ms at 60 fps, 3.0 / 1.5 ms with `render {gpu_slow_ms: 6}` keeping the clock up); compare passes with `gpu_slow_ms`
  set and `node tools/gpu-sample.mjs`, and close every other debug Chrome first (one idle demo tab = 30 % of the GPU).
  Test: `games/demo/tests/postfx.txt`.
  **Direct output** (`RenderConfig { msaa: 1, direct_output: true, .. }`, URL `?direct=1`): a second set of scene
  pipelines (pbr variants, sky, particles; `LDR_OUT` override in `common.wgsl`) runs the composite's colour chain at
  the end of the fragment shader (exposure, ACES, saturation, classic vignette) and draws the main view straight
  into an sRGB view of the canvas: no HDR target write/read, no composite pass. Used per frame when nothing else of
  the composite is on, else the normal path: `stats.render.direct_output`, `direct_blocked` ("not built", "off",
  "debug_view", "bloom", "fxaa", "depth_darkening", "lens_flare", "grade", "grain", "vignette_radius", "water",
  "grass", "size", "render texture", "pipeline", "pipeline pending"); `render {direct_output: false}` forces the composite.
  The LDR set is optional: a pipeline of it the driver cannot build (a phone reported `VK_ERROR_UNKNOWN` for
  `pbr-opaque-eq-2s-ldr`) is a log warning, not an error/overlay, and the composite path renders instead
  (`direct_blocked` "pipeline"; "pipeline pending" until every pipeline of the set is known to build, so a broken
  one is never drawn; its prewarm waits for that too). A driver that fails one usually fails all (PowerVR B-series:
  every LDR pipeline, ~300 ms each), so a canary (`pbr-opaque-ldr`) is built and awaited first and the rest only if
  it works; a failure is remembered in localStorage `wasmonly.direct_output_failed` per GPU + user agent, and the
  next start skips the set and configures the canvas without the sRGB view format, exactly as with direct output off
  (log `direct output: skipped ...`; a new Chrome version retries; remove the key to retry by hand). A WebGPU
  device loss in a session that built the set remembers it too (before the reload: a PowerVR B-series driver lost
  the device ~40 s after building it, on every start). On a PowerVR adapter (`adapter.info.vendor` "img-tec") the
  set is never requested (log `direct output: skipped on a PowerVR GPU ..`; `?direct_powervr=1` forces it). Tests: `?msaa=1&direct=1&direct_fail=1` builds `pbr-opaque-eq-2s-ldr` invalid (late failure, not remembered,
  `games/demo/tests/directfail.txt`), `direct_fail=2` the canary (remembered). Costs ~20 pipelines at
  startup (prewarmed with the rest; `first use: direct output` in the log). Pixels match the composite (title
  screen: mean diff 0.8/255) except semi-transparent surfaces, which blend after the tonemap (a 50 % red cube over
  the sky reads redder), additive particles (exposure only, no curve) and the clear colour (no vignette).
  14 Mpx on a Radeon 780M: GPU frame 10.2-11.0 -> 7.0-7.5 ms. Test: `games/demo/tests/directout.txt`.
- **Resolution:** `render {render_scale}` (0.25..1; the canvas backing store has the scene size too, the browser scales it), `auto_resolution` (default on) adapts it to
  `frame_budget_ms` of whole-frame GPU time (`gpu_ms.frame`); every change reallocates the targets (a 20-35 ms
  hitch at 4K), so it jumps once to a scale that fits and changes at most every 4 s; `stats.render` has `width/height` (scene) and `canvas`.
  Without GPU timestamps (PowerVR; emulate with the page URL `?gpu_timing=0`) frame pacing decides the scale (below).
- **Render settings:** `call render` lists every setting; set any by name (sky, fog_*, bloom*, exposure,
  depth_darkening, vignette, saturation, particles, shadows, ...). Unknown names are an error.
- **Colour grading / looks** (composite pass, no extra pass; defaults neutral = no change): `render {grade: {preset,
  temperature, tint, lift:[r,g,b], gamma, gain, contrast, pivot, split_shadows:'#rrggbb', split_highlights,
  split_balance, saturation}}` in display space after tonemapping (white balance -> lift/gamma/gain -> contrast ->
  split toning -> saturation). Fields merge over the current grade; `preset` (`render` lists `grade_presets`: neutral,
  warm, cool, fade, vivid, noir, night, golden) resets to that look first. Game code: `engine::Grade` (also in the prelude):
  `settings.grade = Grade::preset("night").unwrap()`, tweak fields, `Grade::lerp(&day, &night, sky.night)` per frame. Masking vignette: `vignette_radius` > 0 (fraction of the half
  height) + `vignette_softness`, `vignette_color`, `vignette_roundness` (1 = circle on any aspect); radius 0 = the classic
  darkening. Film grain: `grain` (~0.3 subtle), `grain_size` in device pixels (at `render_scale` 0.5 a size of 2 = one
  rendered pixel; never finer than one), independent per frame (pcg3d hash of cell + frame, no drifting pattern),
  triangular distribution (sum of two uniforms), stronger in the darks (frozen with `freeze_time`). No 3D LUT yet. Test: `games/demo/tests/grade.txt`.
- **Visual checks:** `render '{"debug_view":1}'` = normals, `2` = shadow term, `0` = lit.
- **3D UI:** `call panels` gives every world-panel widget with its on-screen centre (`screen`, CSS px);
  click it for real with `input {x,y}` + `input {button:0}`, or directly with `panel_click {id, widget}`.
- **Sky / day-night:** `call sky` = mode, `time_of_day`, sun/moon elevation, `daylight`, `night`, which body lights
  the scene, ambient; `sky {time: 18.5}` (turns the cycle on), `{cycle, day_length (min per day, 0 = still), mode:
  "atmosphere"|"gradient", clouds, stars, moon, skybox: url|null, skybox_blend, skybox_night_blend}`. The clock follows
  the simulation (`pause` + `step` are deterministic). Everything else via `render` (`sun_azimuth_deg`, ...).
  The cycle overwrites `sun_intensity` and the ambient colours every frame; to dim the lighting indoors set
  `render {sun_scale, ambient_scale}` (0..1, multiplied in after the cycle; the sky keeps its colours).
  Moving sun: shadows follow the light in `shadow_step_deg` steps (default 0.5) with a `shadow_fade_ms` cross-fade
  (default 400; a second shadow-map set is allocated on first use), so the texel grid does not re-snap every frame
  (shimmering edges). `shadow_step_deg: 0` = follow every frame.
  Proof per frame: `stats.render.shadow_hash` (cascade matrices) stays constant between `shadow_steps`;
  `shadow_fade` > 0 while cross-fading. With the shadow cache a step re-renders the new set's cascades k > 0 one per
  frame (cascade k after k frames); until then they hold an older direction, are flagged in
  `stats.render.shadow_stale` (bit k) and their pixels take the previous set (before that fix they read the wrong
  depth and the cross-fade's new-set pixels came out lit: shadows ~10% lighter and grainy for 1-3 frames after every
  step). Test: `games/demo/tests/sunstep.txt`.
- **Opacity:** `MeshRenderer.opacity` (0..1) fades one entity without material copies; it moves to the blend pass
  and keeps its full shadow (0 = invisible, still casts). `set {id|name, opacity}` (applies to children, e.g. glTF).
  An opacity-only change (a fade, the solid-fade switch) leaves the shadow caches alone (`stats.render.shadow_static_rendered`
  stays 0 during a fade; test `games/demo/tests/fadeshadow.txt`).
  `Material.blend_casts_shadow` lets blended materials cast. Test: `games/demo/tests/opacity.txt`.
  **Solid fade** (`render {solid_fade: true}`, `settings.solid_fade`, default off): faded entities look like a 2D
  image with its alpha turned down: only their nearest surface per pixel (culling as the material says; inner bricks
  and far walls disappear), blended once. A depth-only pass (`gpu_ms.fade`) adds the faded entities' depth to the
  scene depth (load + store, no copy: the depth buffer stays compressed); the blend pass tests against it (equal =
  nearest). Until 2026-11-29 it copied the whole scene depth per sample into a second buffer first: 1.3-3.4 ms at
  3839x1903 with 4x MSAA on a Radeon 780M, now ~0.0 ms (Zelda town, GPU frame while a house fades 14 -> 9 ms). Main
  view only; blended materials, alpha-tested ones, water and render textures keep the classic path; blended things
  behind a faded entity (particles, water) are hidden by it. Hi-Z is built right after the opaque pass, before the
  faded depth goes in (what is seen through a faded house is not occlusion-culled); post (depth darkening) sees the
  faded surfaces like opaque ones. Shadows cast
  as before. `stats.render.solid_fade_draws`. Test: `games/demo/tests/solidfade.txt`.
- **First-use hitches / prewarm:** all pipelines are created at startup, but mobile drivers (PowerVR) compile a
  variant on its first draw (tens of ms). On the first frame with a mesh (and again when `solid_fade` or `day_cycle`
  is switched on) the renderer draws one triangle per lazily reached variant (alpha mask, blend, solid fade,
  depth-equal) into a 1x1 scissor, and with a moving sun allocates the second
  shadow-map set. `ctx.renderer.prewarm()` / API `prewarm` repeats it (e.g. at the end of a loading screen).
  The first real use of solid fade, blend draws and the second shadow set logs `first use: <what> (frame took X ms,
  typical Y ms; prewarmed|not prewarmed)`, so a hitch in a phone log can be pinned. Entity commands
  accept `{name}` instead of `{id}`.
  Lens flare: `render {lens_flare: 0..}` (0 = off); test `games/demo/tests/flare.txt` (visible / hidden behind the tower).
- **Water:** `Material::water` + `ctx.spawn_water(name, mat, size, t)` / `ctx.spawn_ocean(mat, y)`; tune `wave_height`,
  `wave_scale`, `water_chop`, `water_clarity`, `water_foam`, `water_vertex_spacing`; `render {water_ssr, water_refraction,
  water_caustics}`. `render {debug_view:1}` shows the water normals.
  `spawn_water` tessellates each axis to the spacing (a 38.8x1.5 m strip at 0.1 m = 388x15 cells; at most 65536 cells,
  beyond that the spacing grows). API: `spawn {water: [x, z], pos, spacing}`. Test: `games/demo/tests/sky.txt`.
  `spawn_ocean` = 5 km, 256 segments, ~145k triangles; phones: `ctx.spawn_ocean_with(mat, y, OceanOpts { radius: 2000.0,
  segments: 64, spacing: Some(0.5) })` (~9k; `ocean_triangles(..)` predicts, the log names the count). API `spawn
  {ocean: y, radius, segments, spacing}` -> triangles. Test: `games/demo/tests/streamkit.txt`.
- **Vertex colours:** `Vertex.color: [u8; 4]` (sRGB + alpha, multiplied with the material's base colour/texture and
  alpha; `Vertex::WHITE` = none; `Vertex::new(pos, normal, uv)`, `.with_color(0xRRGGBB)`). `MeshBuilder::color(0xRRGGBB)`
  colours everything added after it (one material, a colour per brick; `add` multiplies), glTF `COLOR_0` is loaded,
  LOD simplification averages them. Shadows ignore vertex alpha. Demo generator `palette` (`generate {name: "palette"}`).
- **Music:** `call music` -> tracks with `state` (buffering/playing/paused/blocked/error), `time`, `duration`,
  `buffered_pct`; transitions are logged. Simulate a slow network for one path only:
  `curl -X POST "http://localhost:8080/__throttle?kbps=48&match=assets/music"` (`kbps=0` = off).
- **Audio:** `call audio` -> context state, sounds, live voices (with fx, bus), bus volumes, last 32 plays with sim `step`.
  Game code: `audio.is_ready(id)` / `sound_state(id)` (a sound from `ctx.load_sound` is `Loading` first; `play` before
  that returns `None` and warns once per sound), `is_playing(voice)`, `playing_count(id)`, `set_voice_volume(voice, v, fade_s)` (linear ramp on a playing voice, e.g. a looped rain that
  swells), `voice_volume(voice)`, `fade_out(voice, fade_s)` (ramp to 0, then stop); API `audio_voice {voice, volume, fade}`,
  `audio_stop {voice, fade}`. Lip sync: `voice_level(voice)` = loudness at the voice's current position, 0..1 (RMS
  envelope, 40 ms window, made once per sound on decode, divided by the sound's loudest point; not scaled by volume),
  `voice_time(voice)` = seconds into the sound (pitch/detune included, wraps when looped); both `None` once it ended.
  `sound_envelope(id)` = raw 100 Hz RMS (`ENVELOPE_RATE`) + peak. `call audio` shows `time`/`level` per voice and
  `envelope_peak` per sound. They follow the AudioContext clock (real playback), not `pause`/`step`. Test:
  `games/demo/tests/lipsync.txt`. Mixer buses `Bus::{Sfx,
  Voice, Ambience, Ui}`: `Play::new().bus(Bus::Voice)`, `set_bus_volume(Bus::Voice, v)`; API `audio_set {voice_volume}`,
  `audio_play {bus}`.
- **Procedural assets:** `call texgen {preset, apply_to}` and `call sfx {preset, overrides}` iterate on
  textures/sounds without a rebuild (see `.claude/skills/procedural-assets`).
- **Touch:** `call input '{"touch":{"id":1,"x":200,"y":600,"phase":"start"}}'` (then `move`/`end`) uses the same
  path as real fingers; the result's `touch` shows fingers, joystick `axis`, `look_delta`, `pinch`, `taps`,
  `swipes`. Real DOM touch can be simulated with `new PointerEvent('pointerdown', {pointerType:'touch', ...})`.
  Screens without walking (card table, menu): `ctx.input.touch.set_stick_enabled(false)` (API `input {stick:false}`)
  makes every finger a look/tap finger and hides the joystick ring.
- **Debug Chrome is muted** (`--mute-audio`): audio state/API checks work, nothing is audible. Use
  `launch --sound` only when the user wants to listen.
- **GPU-driven scene (main view):** every drawn or shadow-casting entity keeps a persistent object record (bounding
  sphere, LOD table, draw group per LOD level) next to its instance record (`crates/engine/src/gpu_scene.rs`). Per frame
  the CPU only compares each entity with its slot (transform, mesh, material content, opacity, `Lod`) and rebuilds the
  changed ones; one compute pass (`shaders/cull.wgsl`) picks the LOD level, culls frustum + Hi-Z and fills the id lists
  of the main view *and* of every shadow cascade rendered this frame, then each draw group (pipeline, texture, mesh) is
  one `drawIndexedIndirect`. Group slices only change when membership changes (spawn, despawn, material/mesh swap).
  Groups whose conservative bounds (AABB + LOD distance band) cannot be visible are not drawn; draw order per pipeline
  comes from the GPU's nearest-instance readback. The shadow cache marks a layer stale when a changed caster touches
  its light box. `call gpu_scene` = slots, groups, id layout, GPU counters (frustum, occluded, visible, shadow
  instances, LOD levels); test `games/demo/tests/gpuscene.txt`. `material_mut` with unchanged values costs nothing
  (content compared with a snapshot). Render textures and `render {gpu_culling:false}` use the CPU path (same
  records via the shared `classify`); `bridge flicker` uses it too.
- **Depth prepass** (`render {depth_prepass}`, default on, GPU path): opaque groups first write depth only, then shade
  with depth-equal (positions are `@invariant`), so each visible pixel runs the PBR shader once. Overdraw in foliage
  made the opaque pass 2.5x more expensive (Brickhollow 2400x1350: 4.9 -> 1.9 ms). Alpha-tested groups are not in the prepass.
- **Where the cost is:** `call gpu_scene` -> `top_groups` (mesh, members, triangles per draw group, LOD-0 candidates) and
  `gpu.triangles` / `gpu.shadow_triangles` (what the GPU really drew after culling + LOD; `stats.render.gpu_triangles`).
  To split the opaque cost into geometry and shading, compare against a trivial fragment shader: in Brickhollow it was
  1.0 ms of 4.9, the rest was shading x overdraw.
- **Culling/LOD:** `stats.render` has `gpu_culling`, `gpu_frustum_culled`, `gpu_occluded`, `gpu_visible`
  (async readback, 1-3 frames old) and `lod_levels`. On the GPU path `visible` = main-view candidates; `triangles` = drawn in
  the main view (after culling + LOD, readback, plus blended draws), `candidate_triangles` = LOD-0 upper bound of
  everything on the camera's layers before culling. `render {gpu_culling:false}` switches to the CPU path.
- **Frame rate / stutter:** `node tools/bridge.mjs perf [--ms 3000] [--profile]` measures real rAF intervals and
  returns `frame_ms` p50/p95/p99, `missed_frames_pct`, `cpu_phases` (game_fixed, physics, update, engine, render),
  `gpu_ms` per pass (cull, shadow, opaque, blend, hiz, post; WebGPU timestamp queries) and a `verdict`
  (smooth / gpu-bound / cpu-bound / stutter). `--profile [--top 40]` adds a CDP CPU profile (`top_self` functions).
  Live values: `stats.time.phases`, `stats.render.gpu_ms`. When the *user* sees low fps, ask them to press ` while
  it happens: debug mode writes a `"kind":"perf"` line per second (p50/p95/max, slow frames, phases, GPU) into the log.
- **Frame pacing** (`crates/engine/src/pacing.rs`, one engine responsibility; `stats.render.pacing`): frames are drawn on
  every Nth display refresh. The controller starts at the full rate and, per ~0.5 s window, steps down as soon as frames
  miss their slot (late completions or back-pressure skips > 8 %, or with timestamps median GPU frame over the slot, or > 92 % of it with a miss),
  straight to the cadence the GPU time needs; it steps up only with evidence: timestamps (GPU < 85 % of the faster
  slot, jumps to the fastest that fits), else the median submit -> done latency (an upper bound of the GPU time) under
  85 % of the faster slot, or the drawn triangles below 70 % of the load that cadence failed at (remembered per cadence
  for the session; with timestamps too, since an integrated GPU clocks down at the slower cadence and then measures
  too slow for the faster one: 18 ms at 30 fps for work that takes 11 ms at 60). With timestamps a failed step up
  also remembers the GPU time that predicted the fit (`failed_gpu_ms` per cadence): a faster cadence can measure slower
  than the slower one did (PowerVR at 92 Hz: 32 ms at every 6th refresh, 43 ms at every 4th, the compositor's work
  lands inside the frame span), so it and every faster cadence are retried only below 90 % of it and the next step up
  takes the next slower cadence (6 -> 5, not 6 -> 4 -> 5 -> 6 again). Verdicts use the window's median GPU frame
  (above the slot = too slow; above 92 % only with a late / skipped frame in the window, so a tight fit that misses
  nothing keeps its rate; the step-up rule keeps its 85 % margin, so this cannot oscillate);
  when the display changes its refresh rate (Android drops 92 Hz to 60 Hz for a slowly drawing app and back) the
  cadence keeps the frame *duration* (with timestamps: the fastest slot holding the last GPU frame + 10 %), the
  per-cadence memory is dropped, `pacing.refresh_changes` counts it, log `frame pacing: display refresh A -> B Hz ..`;
  back-pressure skips alone (one spike) count as a miss only when that median is above 80 % of the slot; `gpu_recent`
  decays in wall time (0.95 per 16.7 ms), not per drawn frame. Healthy for `wait_s` (5 s, doubled up to 2 min when a step up fails within 4 s) before a step up;
  1 s after any change is not judged (target reallocation). Without timestamps resolution is the second lever: before
  the cadence would drop below `render {pacing_min_fps}` (30) it lowers `render_scale` (to ~90 % of the slot in one
  step), and raises it again at the full rate as far as the latency bound predicts. `render {auto_frame_cap: false}` =
  cadence from `max_fps` only. `render {pacing_hold_fps: 30}` (default 0 = off) is a cadence floor: never slower
  than the slowest cadence still >= 90 % of it (every 3rd refresh at 92 Hz, every 2nd at 56-60 Hz), even when windows
  measure a slower GPU frame; late frames then slip a refresh through back-pressure instead of the cadence dropping
  to 15-18 fps (log `frame pacing: holding every N refreshes ..`, `pacing.hold_fps`, `held_windows`; switching it on
  while slower jumps straight to the floor). Test: `games/demo/tests/pacing_hold.txt`. **GPU spikes:** a timed frame
  > 1.4x the typical one (slow average) and over the slot logs (at most every 2 s) `gpu spike: X ms (typical Y, slot
  Z) - shadow/opaque/blend/post/other ms; triangles, draws, shadow passes (static), particles, lights visible, blobs,
  pipelines pending, N spikes so far` (`stats.render.gpu_spikes` counts them all). `render {max_fps}` (0 = off) stays an optional upper limit: N >= the smallest whole
  divisor keeping the rate <= max_fps (45 on 90 Hz = every 2nd). Phase-locked to the refresh measured from rAF (even
  cadence, no 1/2 vsync judder); skipped refreshes run nothing, the simulation catches up in fixed steps, drawn
  interpolated. **Back-pressure** (simulation and input still run; the GPU / compositor queue never grows: no 100-230 ms
  latency, no dropped "teleport" frames). With fresh GPU timestamps (`pacing.gpu_model`) the queue is *modelled*: every
  submit adds the recent GPU frame (`gpu_recent_ms`, fast attack / slow decay) to a predicted "GPU busy until"; a frame
  is held when the work still queued (`gpu_backlog_ms`) exceeds `max_frames_in_flight - 1` slots (+ 1/4 refresh), or
  6 frames are unresolved, or the latency rule below fires with 2 refreshes of slack where the slot is that short
  (`skipped_fit` counts these). So a GPU that needs 13 ms of a 16.7 ms slot never loses a frame, however late Chrome
  resolves `onSubmittedWorkDone` (1-2 refreshes, 16-40 ms even for 2 ms of work). Until 2026-11-30 the latency rule
  ran whenever the GPU frame was over 75 % of the slot: Zelda at 3839x1903 lost 22 frames in 6 min while houses faded
  (GPU 12.5-14 ms). Without timestamps: a frame is held while the oldest unfinished one is more than
  `max_frames_in_flight - 1` slots (default 2 -> 1 slot) behind its expected completion = baseline (lowest latency of 10 s:
  GPU + Chrome's resolve delay) + learned jitter (75th percentile in healthy windows).
  `stats.render.pacing`: `mode` (timestamps / latency / off), `interval` (= max(`cap_interval`, `auto_interval`)),
  `gpu_frame_ms` (timestamps, or completion-to-completion while GPU-bound; 0 = fits), `baseline_ms`, `jitter_ms`,
  `queue_ms`, `queued`, `late`, `skipped`, `window_miss_pct`, `steps_down/up`, `wait_s`, `failed_triangles` (per
  cadence). Log lines: `frame pacing: every N refreshes (X fps) - Y% missed at Z fps, gpu ~G ms, Tk triangles`, `frame
  pacing: back to every N refreshes (...) - <evidence>`, `frame pacing: scale a -> b (...)`. Test switch: `render
  {gpu_slow_ms}` / URL `?gpu_slow=N` adds N ms of GPU work per frame (compute loop, calibrated with timestamps, hidden
  ones too; counts as 100k triangles per ms in the load memory). Tests: `games/demo/tests/pacing_auto.txt` (in both
  modes: open `?gpu_timing=0` first for the latency path), `pacing.txt`. `stats.time.refresh_hz`, `frame_interval`;
  `bridge perf` counts only drawn frames. While the interval is > 1 the sim clock advances whole refreshes x the
  measured vsync (`time.frame_dt`; the rAF delta is `frame_dt_raw`), so jitter cannot slip a step. Fixed steps still beat
  against the drawn rate (60 Hz steps at 45.9 fps = 1,1,2 per frame: walk cycles and game-moved Transforms judder);
  `ctx.time.lock_fixed_to_frames = true` (API `time {lock_fixed_to_frames, nominal_fixed_dt}`) sets `fixed_dt =
  frame_time / k` every frame (it follows the chosen cadence), `k` = fewest steps no longer than `nominal_fixed_dt`
  (1/60): 45.9 fps -> 2 x 10.9 ms steps, the same count every frame (`time.steps_per_frame`; a late frame runs the steps
  for its extra refreshes). The step length then follows the display, so read `ctx.time.fixed_dt` instead of assuming 1/60.
- **Plastic / glossy look:** `render {ambient_specular: 0..1}` (default 0) adds the ambient sky/ground colours reflected
  with a split-sum fresnel (F0 0.04, albedo for metals) on lit opaque materials, fading with roughness and occluded
  below the surface's horizon: rims and sky sheen outside the sun's highlight (roughness ~0.2 reads as plastic).
  Per material (lit, ALU only, no extra pass): `Material::clearcoat` (0..1) + `clearcoat_roughness` (0.06) = a second
  sharp GGX lobe (F0 0.04) over the base, also in the ambient specular; `Material::subsurface` (0..1) +
  `subsurface_color` (None = albedo) = wrap diffuse for the sun (softer terminator, light into the shade) plus
  unshadowed thin back-light translucency (clustered lights stay plain). LEGO-like: roughness 0.3, clearcoat 1,
  subsurface 0.3. They ride in the unused part of the instance's normal matrix (no layout change). API: `material`
  lists every material; `material {id, roughness, metallic, subsurface, subsurface_color, clearcoat,
  clearcoat_roughness}` sets them. Test: `games/demo/tests/plastic.txt`.
- **Studs without geometry:** `Material::studs = Some(StudRelief::lego(pitch_uv))` (prelude; fields `pitch_uv` = UV
  units per stud, `height` 0.22, `r_base` 0.30, `r_top` 0.272, `bevel` 0.025 in stud units, `strength` 0..1,
  `up_only` true) turns a flat face into a plate of standing LEGO studs: per pixel the view ray enters the stud slab
  at its top and is intersected analytically with the neighbouring stud cylinders (bevel cone + flat cap), the first
  hit's normal replaces the surface normal (and the normal map; clear coat uses it too), the colour map is sampled at
  the hit point, soft shade 0.92..1 by height on a stud and 0.95..1 around a stud's foot. Stud centres sit at
  `(i + 0.5) * pitch_uv`; needs uniform UVs (world UVs). Fades to the flat face where a stud is < ~2 px (no moiré;
  keep a stud colour/normal map for that distance if wanted). Lit materials only; shadows and depth stay flat.
  Quality `render {stud_relief: 0|1|2}` (off / 3x3 / 5x5 neighbours, default 2; only the cells the ray crosses
  are tested, so 1 and 2 cost about the same: +0.6 ms opaque at 14 Mpx full of studs on a Radeon 780M).
  API `material {entity: id|name | id, studs: {pitch_uv, ..} | null}`. Test: `games/demo/tests/studs.txt`.
- **Triplanar (round foliage, rocks):** `Material::triplanar = Some(Triplanar::new(metres_per_tile))` (prelude; field
  `sharpness`, default 4 = blend weight exponent of |normal|, 1 soft .. 8+ sharp) projects base colour, normal map and
  parallax from the world position along x, y and z and blends them by the normal: no UVs needed, no seams or pole
  pinching on spheres. Each axis has its own frame (u, v, axis), the parallax ray is marched per axis (only axes with
  weight > 3 %; up to 3 marches where they blend) with depth along the surface normal; `Material::parallax` stays in
  tile units. Convention as `texgen`: height white = high, normal map +x along +u, +y along +v. World space: a moving
  entity swims through its texture, a floating-origin shift moves the pattern. Studs are skipped; vertex
  displacement and alpha-tested shadows still use mesh UVs. `Material::parallax_fade = Some([start, end])` (metres,
  also for mesh UVs) fades the parallax depth to flat with camera distance and where a pixel covers more than
  ~1/40 of a tile (`smoothstep(0.008, 0.045, uv footprint)`), against far shimmer.
  Mesh UVs and triplanar share the convention: the derivative tangent frame (`cotangent_frame`, which assumes a y-up
  screen) is oriented by the uv gradient, so T / B are the true +u / +v (until 2026-11-26 the mesh-UV path rendered
  normal maps and parallax inverted on front faces; maps tuned by eye before that need 1 - height / -normal xy).
  API `material {entity, triplanar: metres | {tile, sharpness} | null, parallax_fade: [start, end] | null, parallax,
  normal_scale}`; `texgen {preset, apply_to: id|name, normal, parallax}`. Test: `games/demo/tests/triplanar.txt`.
- **Surface shaders (game WGSL in the PBR shading):** `let id = ctx.renderer.add_surface_shader("ice",
  include_str!("ice.wgsl"))?` + `Material { surface: Some(id), surface_params: [[..4], [..4]], .. }` (prelude
  `SurfaceShaderId`). The snippet defines `fn surface(s: SurfaceIn) -> SurfaceOut` (plus its own helpers and consts,
  best prefixed) and replaces the texture / normal-map / parallax / studs / triplanar block of `shade()` in
  `shaders/pbr.wgsl`; lighting (sun, shadows, clustered lights, ambient, ambient specular), fog and tonemapping stay
  the engine's. `SurfaceIn`: `uv`, `world`, `n` (interpolated, back faces mirrored), `t` / `b` (+u / +v tangent frame,
  three vectors: no matrix column indexing), `v` (to the camera), `dpx`/`dpy`/`duvx`/`duvy` (derivatives), `color`
  (vertex colour), `base_color`, `params0`/`params1` (= `surface_params`), `front`, `dist`, `time` (simulation s) and
  the material's `roughness`, `metallic`, `emissive`, `clearcoat`, `clearcoat_roughness`, `subsurface`. `SurfaceOut`:
  `albedo`, `alpha` (alpha test / blend), `normal` (base lobe), `coat_normal` (clear-coat lobe + its ambient specular:
  a smooth coat over a bumpy base), `roughness`, `metallic`, `emissive`, `clearcoat`, `clearcoat_roughness`,
  `subsurface`. `surface_defaults(s)` = what the built-in shading gives without maps (base texture x colours,
  material values): start from it and change fields. Textures: the material's `texture` / `normal_texture` /
  `height_texture` are bound as `base_tex` / `normal_tex` / `height_tex` (+ `base_sampler`) with no fixed meaning.
  Sample with `textureSampleGrad(.., s.duvx, s.duvy)` or `textureSampleLevel` (the blend entry reaches `surface` in
  non-uniform control flow: plain `textureSample` does not compile there). PowerVR rules apply: no runtime index into
  let/var arrays, vector components or matrix columns (`dev.mjs build` lints the game's `.wgsl` files).
  How: the engine compiles pbr.wgsl with the snippet between `// SURFACE_HOOK_BEGIN/END` (default: a pass-through
  `surface`, `SURFACE_HOOK = false`) into its own module and builds its whole pipeline set (opaque, mask, blend, both
  2-sided, depth prepass + depth-equal, solid fade, and the direct-output set when it exists: 14 + 14 pipelines,
  labels `surf-<name>-..`), prewarmed once ready. **Compiled asynchronously** (`createRenderPipelineAsync`, Dawn's
  worker threads; `crate::pipelines`): a synchronous `createRenderPipeline` returns at once but stalls Chrome's GPU
  process at the next frame until every pipeline is built (demo, debug build, shader not in Dawn's disk cache: one
  1.3 s frame; Zelda's first ice bomb: ~250 ms). Now `add_surface_shader` costs ~1 ms, the frames keep coming (max
  25-33 ms in the same test) and the set is installed at the start of the first frame after its last pipeline
  resolved (0.4-1.7 s there). Until then its draws are skipped (drawn whole or not at all); a draw that wanted it logs
  once `late pipeline: surface shader <name> (.. still compiling, requested N ms ago) ..` (a hitch line's log tail
  shows it). Replacing a shader that is ready keeps the old version on screen until the new one is (live edits do
  not blink). So: register surface shaders while loading and let the loading screen wait for
  `ctx.renderer.pipelines_pending() == 0` (progress `pipeline_progress()` = (compiled, requested), direct output
  included). Compiled pipelines land in Dawn's on-disk cache (per GPU + driver + Chrome): the next start or
  registration of the same name + source resolves in a few ms (demo after a reload: 15 ms vs 1.7 s). Built-in pipelines are all created at startup (no lazy
  engine variant exists), so there is no pipeline manifest: the game's own registrations are the list. API
  `pipelines` = `pending`, `progress`, `total_ms` (sum, overlapping), `late`, every async pipeline (label,
  `requested_ms`, `frame`, `compile_ms`, `state` queued/pending/ready/failed/stale, `attempts`), `busy`, `retries`.
  At most 4 compiles run at once (`max_in_flight`), the rest queue. A compile rejected with reason `internal` (the
  device's fault: PowerVR + Chrome 158 once rejected all 28 of the ice set with "A valid external Instance reference
  no longer exists") is retried once; if a pipeline of the set still fails, the shader is **plain**: a log warning,
  no overlay, and its materials render with the built-in PBR shading as if `surface` were `None` (`surface_shader`
  -> `plain: true`; a later successful registration under the same name switches them back). A validation error
  (the shader's fault) is an error + overlay. The direct-output set of a surface shader is compiled after its HDR
  set and only once the built-in direct-output set is known to work (`pending` counts it meanwhile; direct output
  waits for it); on a GPU where that set failed it is never requested. Simulate: page URL `?pipe_fail=1` (every
  async compile fails as internal: tests `surface_fail.txt`) / `?pipe_fail=once` (`surface_fail_once.txt`). Draw groups / batches carry the set in the pipeline code
  (`kind + 4 x set`, blended `2-sided + 2 x set`), so GPU culling, LOD, shadows (the shadow pass and the depth prepass
  use the unchanged vertex shader), the shadow cache and render textures work unchanged. `surface_params` ride in the
  instance's stud slots (studs are off with a surface shader). Up to 62 shaders; not for terrain, water and UI
  materials. Registering a name again replaces the shader in place (same id): live iteration through the API
  `surface_shader {name, wgsl}` (compile errors with line numbers in the log/overlay), `surface_shader` lists them
  (`broken` pipelines, `pending`, `ready`, `direct_output`), `{name, source: true}` returns the WGSL; `material {entity, surface: name|id|null,
  surface_params: [[..],[..]]}`. Example: `games/demo/src/stripes.wgsl` (demo command `surface_demo`). Tests:
  `games/demo/tests/surface.txt`, `surface_direct.txt` (page `?msaa=1&direct=1`).
- **Input lag on a GPU-bound device:** without a limit Chrome queues frames and the screen shows one that is
  up to a second old (desktop repro: 320vw canvas, 7 frames in flight, 1 s latency). The back-pressure of frame pacing
  (`render {max_frames_in_flight}`, default 2; 0 = off; 64 queued = hard cap) prevents it. `stats.render.pacing`:
  `queued`, `latency_ms` (last submit -> done), `queue_ms`, `skipped`, `late`.
- **GPU time, the honest number:** `gpu_ms.frame` = first pass begin to last pass end. It is larger than `total`
  (the sum of the passes) because clears, MSAA resolves and copies run *between* the timed passes;
  `gpu_ms.timeline` has begin/end per pass (cull, shadow, opaque, blend, hiz, post, slow, fade), so the gaps show them;
  `node tools/gpu-sample.mjs --ms 4000` samples it and prints p50/p90 per pass plus the untimed gaps between passes.
  Integrated GPUs lower their clock when a frame is light: at 60 fps the milliseconds barely move when you remove
  work. For A/B comparisons make the GPU the bottleneck first (fixed `render_scale`, then enlarge the canvas:
  `bridge eval "document.querySelector('canvas').style.width='150vw'"` + the same for `height`/`150vh`; a reload
  undoes it) and compare `gpu_ms.frame`.
- **Hi-Z occlusion culling** only runs when the opaque candidates add up to `render {occlusion_min_triangles}`
  (default 100000): below that the depth pyramid costs more than it saves (`gpu_occluded` stays 0, `gpu_ms.hiz` 0).
  It also switches itself off when it culls less than `occlusion_min_ratio` (default 0.08) of the candidates (top-down
  views hide little), then probes again (~70 frames with the pyramid: ~0.6 ms each at 7.3 Mpx); the off time starts at
  5 s and doubles per failed probe up to 60 s (back to 5 s when one passes); `stats.render.hiz_active` shows whether it ran.
- **Shadow cache:** a cascade is re-rendered only when its matrix or its casters (mesh + model matrix) changed.
  Cascades 1.. are fitted `shadow_margin` (0.08) larger and reused while the camera stays inside that margin. A
  changed caster whose shadow lands in a cascade's own depth slice (reach = its size / tan(sun elevation), plus the
  blend band) re-renders that cascade the same frame, so a moving hero never gets a stepped, lagging shadow; only
  changes whose shadow falls elsewhere wait up to `shadow_refresh` frames (`[2,3,4]`). A still scene renders no
  shadow pass at all: `stats.render.shadow_passes_rendered` / `shadow_passes_cached` / `shadow_cascades_rendered`
  (per cascade). `call gpu_scene` lists what changed this frame (`changed`: entity + moved / rebuilt / mesh deformed
  / removed). `render {shadow_cache:false}` = old behaviour (A/B, debugging); render textures invalidate it.
  Test: `games/demo/tests/shadowcache.txt`.
  **Static shadow cache** (`render {shadow_static_cache}`, default on, GPU path): casters that moved or deformed in the
  last 10 s are *dynamic* (cull.wgsl writes them into a second id list per pass). Each cascade keeps a copy with only
  the static casters; when only dynamic casters changed, the cascade keeps its matrix (cascade 0 gets the
  `shadow_margin` too), restores the texel rect where dynamic casters were and are (scissored frag_depth draw from the
  copy, not a full copy: WebGPU copies depth only whole) and draws just the dynamic casters. `stats.render`:
  `shadow_static_rendered`, `shadow_restored_texels`, `shadow_static_why` (totals: [no copy, sun direction, static caster
  changed, cascade re-fitted, other]); `call gpu_scene` -> `dynamic_casters`, `static_changes` (slot, entity, why). A sun
  step re-renders the new set's cascades one per frame (cascade k after k frames). Brickhollow walking at 2400x1350: shadow 3.5-5 ms -> 0.8-1.5 ms.
- **Sun shadow lookup (per pixel, `shadow_factor` in `shaders/pbr.wgsl`):** written for the cheapest path, since it
  was a third of the opaque pass on a PowerVR phone (26 of 80 ms at 2.5 Mpx). Everything constant per frame comes
  from the CPU (`Globals`, filled in `renderer.rs` once the cascade matrices are final): `view_z` (view depth = one
  dot product), `shadow_band_a/b` (`clamp(vz * a + b)` per cascade, summed = cascade index + blend weight: no loop,
  no select chains), `shadow_u/v/w[cascade + 4 * previous set]` (three rows from the world position straight to the
  texel coordinate and the compare depth; uv flip, map size, half texel and depth bias folded in; a stale cascade
  after a sun step holds the previous set's rows), `shadow_k` (normal offset, array layer), `shadow_params`. Per
  pixel: 1 branch, no matrix, no `textureDimensions`, 4 bilinear compare taps (= 3x3 PCF; tap positions from one
  vec4 reciprocal), 8 only in the transition band (the last 15% of each cascade but the last). Same picture as
  before (shadow term old vs new in one frame: 224-977 of 3.6 M pixels differ, two captures of one frame 0-400).
  Radeon 780M, shadow term alone (16 evaluations per pixel so it can be measured, 2534x1414, 1x MSAA, old and new
  path in one shader switched per frame): demo 6.9 -> 3.8 ms, open world 4.8 -> 2.8 ms (separate builds: 4.9 -> 3.4,
  5.2 -> 2.4); a desktop GPU is bound by the 4 taps, a phone gains more from the removed arithmetic.
  `render {shadow_dither: true}` (default off) picks one of the two cascades per pixel in the band with a fixed
  dither instead of blending them: 4 taps everywhere (3.8 -> 3.3 / 2.8 -> 2.5 ms), at the price of a fine stipple
  on soft shadow edges inside the bands; `gpu_ab` measures it (variant `shadow dither`).
  Not done, on purpose: temporal reprojection of the shadow term (a forward renderer has no shadow buffer to
  reproject: it needs a full-resolution screen-space shadow pass, a history target and a depth-based reprojection
  per pixel = more texture reads and tile bandwidth than the 4 taps it would save, plus ghosting under moving
  casters and the sun-step cross-fade), and an early-out tap (one compare tap cannot prove the 4x4 footprint is
  uniform: it changes edges).
- **Shadow modes** (`render {shadow_mode: "realtime"|"baked"|"blob"}`, `settings.shadow_mode = ShadowMode::Baked`,
  switchable at runtime, e.g. from a graphics menu): *realtime* = the cascades above. *baked* = one shadow map over the
  whole `shadow_distance` range, fitted `shadow_bake_margin` (0.5) larger so walking re-bakes it only when the camera
  leaves that margin; its static casters are cached in the static copy (re-baked when one changes), moving casters are
  drawn over a restored rect of it as usual, and the pixel shader does **one** hardware-filtered compare tap (2x2 PCF)
  with no cascade selection or band (`shadow_bake_taps: 4` = the 3x3 PCF, softer, still one map; `0` = one plain `textureLoad` texel compared by hand,
  hard pixelated edges, no compare sampler: for GPUs that emulate depth-compare filtering, `gpu_ab` variant
  `shadows baked texel`; `render {shadow_map_size}` (512..4096, default 2048, reallocates the maps) shrinks the
  maps, `gpu_ab` variant `shadows baked 1024`). Entities with the
  `BlobShadow` component (prelude; `BlobShadow::new(radius).offset(feet).height(..).opacity(..).reach(..)`) and their
  children cast no map shadow there but a soft disc instead: the projection along the sun of the point `height` (0.5 m)
  above the centre, so it shifts away from the sun like a real shadow (straight below, a figure seen from behind and
  above hides it; ~figure height works: Zelda knight radius 0.7, height 1.2). *blob* = no shadow map and no shadow pass at all, only the blobs. The baked lookup
  reads its rows with constant indices (`select` between the current and previous set). Blobs are **decals in the
  blend pass** (`vs_blob`/`fs_blob` in `shaders/particles.wgsl`, pipeline `blob-decals`, LDR twin for direct output):
  one screen quad per blob (up to 16 nearest the camera, `Globals.blobs`) covering the box it can reach; the pixel's
  world position comes from the scene depth and the colour is *multiplied* (sun, ambient and lights alike; on a real
  shadow it gets darker, accepted). Footprint: whatever lies up to `reach` (2.5 m) below the centre, fading with
  depth, and up to half the height above it (GPU grass blades), fading out by the height (the figure itself stays
  lit), faded by fog; no geometry, no z-fighting, works on slopes and steps, and the PBR shader carries no blob code
  (until 2026-12-03 a per-pixel loop there cost a PowerVR phone ~3 ms on every pixel). Blobs force the blend pass.
  `render {blob_opacity}` (0.6) scales all of them. Trade-offs: baked edges show texel steps close up (one tap over a larger map; Zelda-like shadow distances of
  ~45 m keep texels at a few cm), a blob is a disc, not the hero's silhouette. `stats.render.shadow_mode`,
  `blob_shadows`; API `set {id|name, blob_shadow: radius | {radius, opacity, offset, reach} | null}`; `gpu_ab`
  measures `shadows baked`, `shadows baked 4 taps`, `shadows blob only`. A rebuilt dynamic caster (material flash) now
  stays dynamic instead of re-rendering the static copies. Test: `games/demo/tests/shadowmode.txt`.
- **Blend pass skip:** with no transparent draws, particles or water the opaque pass resolves straight into the HDR
  target (saves a load + store of the 4x MSAA target).
- **Instance upload:** every drawn or shadow-casting entity owns a stable slot in the instance buffer (`InstancePool`
  in `renderer.rs`; a faded entity has a second slot for its shadow copy). A record is uploaded only when it changed;
  draws go through 4-byte id lists (`visible_ids`: written by `cull.wgsl` on the GPU path, by the CPU for blended
  draws and on the CPU path), so a changing visible set no longer shifts the records. Unused slots are freed after a
  few frames. `stats.render.instance_upload_bytes` (records + objects + args + ids), `instance_slots`. Brickhollow
  walking: ~500 KB -> ~5 KB per frame. The audio listener is only updated for positional voices and a
  moved camera. Pacing with `onSubmittedWorkDone` was tried and is much worse on the main thread (the promise
  resolves late).
- **Benchmarking against other engines:** count frames engine-neutrally (hook on `getCurrentTexture`), run Chrome
  uncapped (`--disable-gpu-vsync --disable-frame-rate-limit`), and make sure the GPU is quiet first: the Windows
  counter `\GPU Engine(*engtype_3D)\Utilization Percentage` per process shows other browsers or an idle debug
  Chrome still rendering the demo (on an integrated GPU they halve the numbers).

## Code map

| Path | What |
|---|---|
| `crates/engine/src/app.rs` | `Game` trait, `Ctx`, frame loop (fixed step + rAF), input listeners |
| `crates/engine/src/renderer.rs` | WebGPU forward PBR into an HDR target, shadows, MSAA, instancing, mips, LOD pick, CPU/GPU culling switch, views (canvas + render textures), layers |
| `crates/engine/src/post.rs` | HDR targets, bloom (dual-filter mips), depth darkening, ACES composite; sky + particle pipelines |
| `crates/engine/src/render_texture.rs` | render to texture (portraits, mirrors), PNG export to a blob URL |
| `crates/engine/src/particles.rs` | CPU-simulated particle systems (fixed step, presets), instanced billboards |
| `crates/engine/src/animation.rs` | glTF clips (step/linear/cubic), `Animator` crossfades, CPU skinning + morph targets (`Deformer`) |
| `crates/engine/src/character.rs` | `CharacterController` (rapier KCC: slopes, steps, snap, coyote/jump buffer) + `ThirdPersonCamera` |
| `crates/engine/src/screens.rs` | `ScreenStack`/`Screen`/`Trans` (title/menu/play/pause), scenes = entity groups loaded/unloaded together |
| `crates/engine/src/save.rs` | save slots (localStorage, versioned JSON) + blobs (IndexedDB) |
| `crates/engine/src/geom.rs` | geometry kit for procedural content (`MeshBuilder`: parts, walls with openings, extrude, sweep, lathe) + generator registry |
| `crates/engine/src/batch.rs` | static batching (`batch_static`) + `Motion` (spin/sway/bob instance animation) |
| `crates/engine/src/sky.rs` | atmosphere model (CPU twin of `shaders/sky_lut.wgsl`), day/night cycle, `SkyState`, skybox loading, `sky` command |
| `crates/engine/src/water.rs` | `spawn_water`, `spawn_ocean` (camera-following radial mesh), `Ocean` |
| `crates/engine/src/lights.rs` | clustered lighting (16x9x24 froxels, point + `SpotLight`, up to 2048) |
| `crates/engine/src/terrain.rs` | heightmap terrain: chunk LOD + skirts, splat material, heightfield colliders, streaming, edits, scatter rules |
| `crates/engine/src/vegetation.rs` | GPU grass (vertex-shader placed blades) |
| `crates/engine/src/streaming.rs` | streaming layers (cells = scenes) + floating origin (`ctx.origin`, `shift_origin`) |
| `crates/engine/src/pacing.rs` | frame pacing: automatic cadence (refresh divisor), back-pressure, completion tracking, `stats.render.pacing` |
| `crates/engine/src/gpu_scene.rs` | GPU-driven scene: persistent objects + draw groups, change detection, `cull.wgsl` dispatch, readback |
| `crates/engine/src/gpu_cull.rs` | Hi-Z occlusion pyramid |
| `crates/engine/src/panel.rs` | world panels: Canvas2D widgets -> texture on a quad, ray/UV hit test |
| `crates/engine/src/audio.rs` | Web Audio, 3D panner voices, per-voice effect chain (filters, echo, reverb, distortion, pan, detune) |
| `crates/engine/src/audio/music.rs` | streamed music (`<audio>` + range requests), crossfade, prefetch, music bus |
| `crates/engine/src/audio/synth.rs` | deterministic sfx synthesizer + 16 presets |
| `crates/engine/src/texgen.rs` | procedural seamless textures (16 presets, `noise` crate) |
| `crates/engine/src/i18n.rs` | localisation: string tables (JSON, plurals, placeholders), locale choice (localStorage, `?lang=`), `{locale}` asset paths, translation check |
| `crates/engine/src/jobs.rs` | job system: serial on stable, rayon Web Workers with the `threads` feature |
| `crates/engine/src/touch.rs` | multi-touch gestures: joystick, look, pinch, tap, hold, swipe |
| `crates/engine/src/mesh.rs` | primitives, `simplify_cluster` (auto LOD) |
| `crates/engine/src/shaders/*.wgsl` | `common.wgsl` (layouts, sky, fog) is prepended to pbr/shadow/sky/particles; `cull`, `hiz`, `mipgen`, `post` are standalone |
| `crates/engine/src/debug.rs` | the AI API (`COMMANDS` table = `help` output) |
| `crates/engine/src/debugmode.rs` | ` debug mode: input + camera log -> dev server `/__debuglog` -> `logs/` |
| `crates/engine/src/physics.rs` | rapier3d wrapper, `Body` component, collision events, triggers, overlap/sphere/ray queries |
| `crates/engine/src/gltf_loader.rs` | `.glb` loading via fetch + createImageBitmap, per-URL cache |
| `crates/engine/src/ui.rs` | DOM HUD slots, `data-action` clicks, `WorldLabel` positioning |
| `games/demo/` | example game; `assets/` is copied to `dist/assets/` |
| `tools/asset-cook/` | native russimp/Assimp cooker: OBJ/FBX/DAE/... -> `.glb` |
| `tools/bridge.mjs` | CDP bridge CLI + MCP server |
| `tools/script.mjs` | scripted test runs (`bridge run`, MCP `run_script`) |
| `tools/qa.mjs` | build check, flicker scan, perf capture |
| `tools/new-game.mjs` | scaffold for a standalone game repository |
| `HANDOFF.md` | guide for agents building a game on the engine elsewhere |

## Rules

- Target is `wasm32-unknown-unknown` only. Do not add native code paths, WebGL, or other browsers.
- Toolchains are pinned: stable `rust-toolchain.toml` (1.99.0) for everything; the threads backend
  alone uses the nightly in `Cargo.toml` `[workspace.metadata.wasmonly]`. The engine core must keep
  building on stable: put parallel code behind `engine::jobs`, never `#![feature]` or rayon directly.
- Bump a pinned toolchain only on purpose, together with a full build of both variants.
- One way per task: WGSL only, `.glb` only at runtime (convert others with `asset-cook`), hecs, rapier.
- Adding an engine command: add it to `COMMANDS` and the `match` in `debug.rs`.
  Game-specific commands go in `Game::debug_command` + `debug_commands`. Engine commands win on a name clash: the
  game's is never called (startup warning, `help` marks it `shadowed_by_engine`). `help` also lists the commands of
  `ScreenStack` screens that are not on top (`"screen"`, `"active": false`); calling one names the screen to switch to.
- `wasm-bindgen` in `Cargo.toml` is pinned to the installed CLI version (`wasm-bindgen --version`).
- Input: `input.key` = held; `key_pressed` = edge — in `update` per frame, in `fixed_update` latched since the last
  fixed step (short taps and taps while paused are never lost). Jump/fire-style actions: `key_down_or_pressed`.
  Every new action gets a scripted test with a short tap (`key Space` + `step N` while paused).
