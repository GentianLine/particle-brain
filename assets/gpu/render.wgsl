// GPU render pass: rasterizes the canonical particle buffer into a layered 2D view.
// One instanced draw per category (sense -> matter -> motor -> brain) so overdraw order is
// fixed without a depth buffer. The particle buffer is read through a *storage* binding (not
// a vertex buffer); each instance is one particle and the quad corners are generated
// procedurally in the vertex shader. Because the quads are screen-space axis-aligned (w=1),
// the per-corner pixel position interpolates exactly to each fragment's pixel coordinate, so
// the fragment needs no `position` builtin of its own.
//
// Camera: u_scale = pixels-per-sim-unit (base fit * zoom), u_off_x/u_off_y = screen-pixel pan.
// A centering transform maps sim -> screen; zoom/pan are applied by the CPU via these uniforms.

struct RenderOpts {
    u_sim_w       : f32, // sim world width
    u_sim_h       : f32, // sim world height
    u_tex_w       : f32, // render target width (px)
    u_tex_h       : f32, // render target height (px)
    u_num_types   : f32, // matter color palette size
    u_particle_size: f32,
    u_cat         : f32, // current draw category: 0 sense, 1 matter, 2 motor, 3 brain
    u_type_offset : f32, // base integer type for this band (matter=0, brain=numTypes, ...)
    u_band_count  : f32, // number of integer types in this band (validity check)
    u_scale       : f32, // pixels per sim unit (base fit * zoom)
    u_off_x       : f32, // screen-pixel pan offset x
    u_off_y       : f32, // screen-pixel pan offset y
};

@group(0) @binding(0) var<uniform> opts : RenderOpts;
@group(0) @binding(1) var<storage, read> particles : array<f32>; // 11 floats each

struct VSOut {
    @builtin(position) pos: vec4f,
    @location(0) px        : vec2f, // this corner's position in target pixel space (interpolated)
    @location(1) center_px : vec2f, // particle center in target pixel space
    @location(2) radius_px : f32,   // base radius in pixels (category-specific)
    @location(3) color     : vec4f, // base fill color
    @location(4) hue       : f32,   // target-color hue for sense/motor neurons (0..1)
    @location(5) signal    : f32,   // firing / perception magnitude [0,1]
};

const QUAD: array<vec2f, 4> = array<vec2f, 4>(
    vec2f(-1.0, -1.0),
    vec2f( 1.0, -1.0),
    vec2f(-1.0,  1.0),
    vec2f( 1.0,  1.0),
);

fn hsl(h: f32, s: f32, l: f32) -> vec3f {
    let hue = (h % 1.0) * 6.0;
    let c   = (1.0 - abs(2.0*l - 1.0)) * s;
    let x   = c * (1.0 - abs((hue % 2.0) - 1.0));
    let m   = l - c / 2.0;
    var rgb: vec3f;
    if     (hue < 1.0) { rgb = vec3f(c, x, 0.0); }
    else if (hue < 2.0){ rgb = vec3f(x, c, 0.0); }
    else if (hue < 3.0){ rgb = vec3f(0.0, c, x); }
    else if (hue < 4.0){ rgb = vec3f(0.0, x, c); }
    else if (hue < 5.0){ rgb = vec3f(x, 0.0, c); }
    else               { rgb = vec3f(c, 0.0, x); }
    return rgb + m;
}

@vertex fn vs(
    @builtin(vertex_index) vi : u32,
    @builtin(instance_index) ii : u32,
) -> VSOut {
    let base = ii * 11u;
    var out: VSOut;
    let x   = particles[base + 0];
    let y   = particles[base + 1];
    let ty  = particles[base + 4]; // particle type (f32)
    let sig = clamp(particles[base + 6], 0.0, 1.0);

    // sim -> screen: center the world, apply camera scale (zoom) + pan offset. y is flipped.
    let cx = opts.u_tex_w * 0.5 + (x - opts.u_sim_w * 0.5) * opts.u_scale + opts.u_off_x;
    let cy = opts.u_tex_h * 0.5 - (y - opts.u_sim_h * 0.5) * opts.u_scale + opts.u_off_y;
    let center_px = vec2f(cx, cy);

    // Local index within this category's band (exact; dead brains are dormant -> clipped).
    let local = floor(ty) - opts.u_type_offset;

    var radius_sim: f32;
    var vis: f32;          // per-category display scale (bigger than matter so layers read)
    var col: vec4f;
    var hue: f32;
    // Palette offset +0.25 shifts matter hues to green..red-orange, skipping the yellow/gold
    // zone (hue 0.1-0.2) so gold brains are unambiguous. Neurons use the same offset to match.
    if (opts.u_cat == 1.0) {            // MATTER: solid colored dot
        hue = fract(local / max(opts.u_num_types, 1.0) + 0.25);
        radius_sim = opts.u_particle_size * 0.5;
        vis = 2.6;
        col = vec4f(hsl(hue, 0.78, 0.56), 1.0);
    } else if (opts.u_cat == 0.0) {     // SENSE: working-hue footprint (fades inward) + gold center dot, sized by perception
        hue = fract(local / max(opts.u_num_types, 1.0) + 0.25);   // color of the matter it senses
        radius_sim = 2.0 + 4.0 * sig;   // size scales with the sense amplitude
        vis = 1.6;
        col = vec4f(hsl(hue, 0.80, 0.52), 1.0);   // working hue (gold center dot added in fs)
    } else if (opts.u_cat == 2.0) {     // MOTOR: colored halo (matter it drives) + gold center dot, PULSES with firing
        hue = fract(local / max(opts.u_num_types, 1.0) + 0.25);   // color of the matter it drives
        radius_sim = 2.4 + 5.0 * sig;   // size pulses with the firing amplitude
        vis = 2.1;
        col = vec4f(hsl(hue, 0.85, 0.60), 1.0);   // working hue (gold center dot added in fs)
    } else {                            // BRAIN: small bone-white circle, slightly larger than matter
        radius_sim = 2.2;               // rendered ~1.7x a matter dot (matter product = 2.6 vs brain 4.4)
        vis = 2.0;
        col = vec4f(0.96, 0.93, 0.84, 1.0);   // bone/ivory off-white (not gold — avoids clashing with orange matter)
    }

    // Clip dead/dormant particles (e.g. a brain slot that died -> dormant type).
    if (local < 0.0 || local >= opts.u_band_count) {
        out.pos = vec4f(0.0, 0.0, -10.0, 1.0);
        out.px = center_px;
        out.center_px = center_px;
        out.radius_px = 0.0;
        out.color = col;
        out.hue = hue;
        out.signal = sig;
        return out;
    }

    let rpx = radius_sim * opts.u_scale * vis;
    let corner_px = center_px + QUAD[vi] * rpx;
    // Builtin position must be NDC/clip space [-1,1]; keep pixel coords in the `px` varying.
    let clip_x = corner_px.x / opts.u_tex_w * 2.0 - 1.0;
    let clip_y = 1.0 - corner_px.y / opts.u_tex_h * 2.0;
    out.pos = vec4f(clip_x, clip_y, 0.0, 1.0);
    out.px = corner_px;
    out.center_px = center_px;
    out.radius_px = rpx;
    out.color = col;
    out.hue = hue;
    out.signal = sig;
    return out;
}

@fragment fn fs(in_ : VSOut) -> @location(0) vec4f {
    // in_.px interpolates across the (screen-space axis-aligned) quad to the fragment's pixel
    // coordinate, so this is exactly gl_FragCoord.xy for our geometry.
    let local = in_.px - in_.center_px;
    let d = length(local);

    if (opts.u_cat == 1.0) {           // MATTER: crisp circle
        let a = smoothstep(in_.radius_px, in_.radius_px * 0.35, d);
        return vec4f(in_.color.rgb, in_.color.a * a);
    }

    if (opts.u_cat == 0.0) {           // SENSE: working-hue gradient fading inward + bone-white center dot ON TOP, scaled by perception
        let rc = in_.radius_px;
        let ramp = smoothstep(rc * 0.35, rc * 0.95, d);      // fades inward (low near center -> high at rim)
        let edge = 1.0 - smoothstep(rc * 0.95, rc * 1.0, d); // soften the outer boundary
        let body = ramp * edge;
        let dot_r = max(1.6, rc * 0.42);
        let dot = 1.0 - smoothstep(dot_r * 0.30, dot_r, d); // bone center dot (ascending edges)
        let bone = vec3f(0.96, 0.93, 0.84);
        let s = in_.signal;
        let a_body = body * (0.35 + 0.65 * s);               // hue footprint scales with perception
        let a_dot  = dot * (0.60 + 0.40 * s);                // bone dot, also scales with perception
        // Bone dot composited ON TOP of the gradient so it pops.
        let a_out  = clamp(a_dot + a_body * (1.0 - a_dot), 0.0, 1.0);
        let col    = (bone * a_dot + in_.color.rgb * a_body * (1.0 - a_dot)) / max(a_out, 0.001);
        return vec4f(col, a_out);
    }

    if (opts.u_cat == 2.0) {           // MOTOR: colored halo (matter it drives) + bone-white center dot ON TOP, PULSES with firing
        let rc = in_.radius_px;
        let halo = 1.0 - smoothstep(rc * 0.20, rc * 1.0, d);   // working-hue glow fading outward
        let dot_r = max(2.0, rc * 0.28);                        // small center dot (not a big disc)
        let dot = 1.0 - smoothstep(dot_r * 0.35, dot_r, d);    // crisp small bone dot
        let bone = vec3f(0.96, 0.93, 0.84);
        let s = in_.signal;
        let a_halo = halo * (0.65 + 0.35 * s);                 // colored halo, clearly visible
        let a_dot  = dot * (0.90 + 0.10 * s);                  // bone center, always crisp
        // Bone dot composited ON TOP of the gradient so it pops.
        let a_out  = clamp(a_dot + a_halo * (1.0 - a_dot), 0.0, 1.0);
        let col    = (bone * a_dot + in_.color.rgb * a_halo * (1.0 - a_dot)) / max(a_out, 0.001);
        return vec4f(col, a_out);
    }

    // BRAIN: solid gold circle, slightly larger than matter. All edges ascending and confined
    // to d <= rc so nothing leaks past the square instance boundary.
    let rc = in_.radius_px;
    let body = 1.0 - smoothstep(rc * 0.85, rc * 1.0, d);     // solid disc with a soft outer edge
    return vec4f(in_.color.rgb, body);
}
