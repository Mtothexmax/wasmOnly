//! Blob shadows: a soft dark disc on whatever lies below an entity, computed per pixel in the PBR
//! shader (no geometry, no z-fighting, follows steps and slopes). Drawn in the `baked` and `blob`
//! shadow modes (`RenderSettings::shadow_mode`); there the entity and its children cast no
//! shadow-map shadow. The blob darkens only the sun term (ambient light stays), like a real shadow.

use glam::Vec3;

/// Gives an entity a blob shadow in the `baked` / `blob` shadow modes. The blob centre is the
/// entity's position + `offset` (put it at the feet); pixels up to `reach` metres below it are
/// darkened (fading with depth), pixels above it never are (the entity's own body).
#[derive(Clone, Copy, Debug)]
pub struct BlobShadow {
    /// Radius of the disc (m).
    pub radius: f32,
    /// Darkness at the centre, 0..1 (multiplied with `render.blob_opacity`).
    pub opacity: f32,
    /// From the entity's origin to the blob centre (world axes, m).
    pub offset: Vec3,
    /// How far below the centre the blob still reaches (m): a jumping hero's blob fades out.
    pub reach: f32,
    /// Height above the centre (m) whose shadow the disc is: the disc is the projection of that
    /// point along the sun onto the ground, so it shifts away from the sun like a real shadow and is
    /// not hidden under the figure for a camera looking from the side. 0 = straight below.
    pub height: f32,
}

impl BlobShadow {
    pub fn new(radius: f32) -> Self {
        BlobShadow { radius, opacity: 1.0, offset: Vec3::ZERO, reach: 2.5, height: 0.5 }
    }
    pub fn offset(mut self, offset: Vec3) -> Self {
        self.offset = offset;
        self
    }
    pub fn opacity(mut self, opacity: f32) -> Self {
        self.opacity = opacity;
        self
    }
    pub fn height(mut self, height: f32) -> Self {
        self.height = height;
        self
    }
    pub fn reach(mut self, reach: f32) -> Self {
        self.reach = reach;
        self
    }
}

/// Entity bits of every entity with a `BlobShadow` and of all their descendants (they cast no
/// shadow-map shadow in the baked / blob modes). Empty when no entity has one.
pub(crate) fn blob_family(world: &hecs::World) -> crate::scene::FxSet<u64> {
    let mut set: crate::scene::FxSet<u64> = Default::default();
    let roots: Vec<hecs::Entity> = world.query::<(hecs::Entity, &BlobShadow)>().iter().map(|(e, _)| e).collect();
    if roots.is_empty() {
        return set;
    }
    for &r in &roots {
        set.insert(r.to_bits().get());
    }
    for (e, p) in world.query::<(hecs::Entity, &crate::scene::Parent)>().iter() {
        let mut cur = p.0;
        for _ in 0..16 {
            if set.contains(&cur.to_bits().get()) || roots.contains(&cur) {
                set.insert(e.to_bits().get());
                break;
            }
            match world.get::<&crate::scene::Parent>(cur) {
                Ok(pp) => cur = pp.0,
                Err(_) => break,
            }
        }
    }
    set
}
