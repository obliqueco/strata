fn pcg3(v0: vec3u) -> vec3u {
    var v = v0*1664525u+1013904223u;
    v.x += v.y*v.z; v.y += v.z*v.x; v.z += v.x*v.y;
    v ^= v>>vec3u(16u);
    v.x += v.y*v.z; v.y += v.z*v.x; v.z += v.x*v.y;
    return v;
}

fn cell_hash(c: vec3i, n: i32, seed: u32) -> vec4f {
    let q = vec3u(((c%n)+n)%n);
    let h = pcg3(q+vec3u(seed*7919u,seed*104729u,seed*1299709u));
    return vec4f(vec3f(h>>vec3u(8u))/16777216.0,f32((h.x^(h.y<<7u))&0xffffu)/65536.0);
}

fn lumps(x: vec3f, n: i32, seed: u32) -> f32 {
    let q = x*f32(n);
    let c = vec3i(floor(q));
    let f = fract(q);
    var m = 0.0;
    for (var k = -1; k <= 1; k++) {
        for (var j = -1; j <= 1; j++) {
            for (var i = -1; i <= 1; i++) {
                let d = vec3i(i,j,k);
                let h = cell_hash(c+d,n,seed);
                let v = (vec3f(d)+h.xyz-f)/mix(0.6,1.0,h.w);
                m = max(m,1.0-dot(v,v));
            }
        }
    }
    return m;
}

fn gradient(h: vec4f) -> vec3f { return h.xyz*2.0-1.0; }
fn swell(x: vec3f, n: i32, seed: u32) -> f32 {
    let q = x*f32(n);
    let c = vec3i(floor(q));
    let f = fract(q);
    let u = f*f*f*(f*(f*6.0-15.0)+10.0);
    var v = array<f32,8>();
    for (var i = 0; i < 8; i++) {
        let d = vec3i(i&1,(i>>1)&1,i>>2);
        v[i] = dot(gradient(cell_hash(c+d,n,seed)),f-vec3f(d));
    }
    let a = mix(mix(v[0],v[1],u.x),mix(v[2],v[3],u.x),u.y);
    let b = mix(mix(v[4],v[5],u.x),mix(v[6],v[7],u.x),u.y);
    return mix(a,b,u.z);
}

fn swells(x: vec3f, n: i32, seed: u32) -> f32 {
    return swell(x,n,seed)+0.5*swell(x,n*2,seed+1u)+0.25*swell(x,n*4,seed+2u);
}

@compute @workgroup_size(4,4,4)
fn cloud_noise(@builtin(global_invocation_id) id: vec3u) {
    let x = (vec3f(id)+0.5)/vec3f(textureDimensions(noise_out));
    let bend = vec3f(swell(x,4,61u),swell(x,4,62u),swell(x,4,63u));
    let y = x+bend*0.035;
    let a = lumps(y,5,11u)*0.56+lumps(y,11,12u)*0.29+lumps(y,23,13u)*0.15;
    let b = lumps(y.zxy+0.37,6,21u)*0.56+lumps(y.zxy+0.37,13,22u)*0.29+lumps(y.zxy+0.37,27,23u)*0.15;
    let z = x+bend*0.11+0.05*vec3f(swell(x,9,64u),swell(x,9,65u),swell(x,9,66u));
    let r = 1.0-abs(swell(z,5,31u))*2.3;
    let s = 1.0-abs(swell(z,10,32u))*2.3;
    let t = 1.0-abs(swell(z,21,33u))*2.3;
    let fibre = clamp(r*0.5+s*0.32+t*0.18,0.0,1.0);
    let slow = clamp(0.5+0.62*swells(x,3,41u),0.0,1.0);
    textureStore(noise_out,id,vec4f(a,b,fibre,slow));
}

@compute @workgroup_size(4,4,4)
fn filter_noise(@builtin(global_invocation_id) id: vec3u) {
    if (any(id>=textureDimensions(noise_out))) { return; }
    var s = vec4f(0);
    for (var i = 0u; i < 8u; i++) {
        s += textureLoad(shapes,2u*id+vec3u(i&1u,(i>>1u)&1u,i>>2u),0);
    }
    textureStore(noise_out,id,s*0.125);
}
