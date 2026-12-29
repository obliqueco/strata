fn corner(i:u32)->vec2f {
    return vec2f(f32((0x32u>>i)&1u),f32((0x2cu>>i)&1u))*2.-1.;
}

@group(0) @binding(1) var wave_out: texture_storage_2d<rgba16float,write>;
@group(0) @binding(2) var ocean: texture_2d<f32>;
@group(0) @binding(3) var linear_repeat: sampler;

const warm = vec3f(1.0,0.735,0.43);
const mist = vec3f(0.62,0.76,0.9);
fn hash(p:vec2f)->f32 {
    var v = fract(p.xyx * vec3f(.1031,.1030,.0973));
    v += dot(v,v.yzx+33.33);
    return fract((v.x+v.y)*v.z);
}
fn noise(p:vec2f)->f32{
    let i=floor(p);
    let u=smoothstep(vec2f(0),vec2f(1),fract(p));
    return mix(mix(hash(i),hash(i+vec2f(1,0)),u.x),mix(hash(i+vec2f(0,1)),hash(i+1.),u.x),u.y);
}
fn fbm(p:vec2f)->f32{
    return .51*noise(p)+.26*noise(p*2.13)+.14*noise(p*4.4)+.09*noise(p*9.2);
}

@group(0) @binding(4) var mirror: texture_2d<f32>;
@group(0) @binding(5) var maps: texture_2d_array<f32>;
@group(0) @binding(6) var relief: texture_2d<f32>;
@group(0) @binding(13) var subject_depth: texture_depth_2d;
@group(0) @binding(14) var shadow_filter: sampler_comparison;
@group(0) @binding(24) var detail_maps: texture_2d_array<f32>;

@group(0) @binding(50) var surface_filter:sampler;
struct ScenePixel {
    @location(0) radiance:vec4f,
    @location(1) depth:f32,
}
struct Material{base:vec3f,normal:vec3f,arm:vec3f}
fn unpack_material(color:vec4f,surface:vec4f)->Material{
    let xy=surface.xy*2.-1.;
    let normal=vec3f(xy,sqrt(saturate(1.-dot(xy,xy))));
    return Material(pow(color.rgb,vec3f(2.2)),normal,vec3f(color.a,surface.ba));
}
fn material(uv:vec2f,layer:i32,lod:f32)->Material{
    return unpack_material(textureSampleLevel(maps,linear_repeat,uv,layer,lod),
                           textureSampleLevel(maps,linear_repeat,uv,layer+1,lod));
}
// Gradients keep ground textures sharp at grazing angles.
fn ground(uv:vec2f,layer:i32,dx:vec2f,dy:vec2f)->Material{
    return unpack_material(textureSampleGrad(maps,linear_repeat,uv,layer,dx,dy),
                           textureSampleGrad(maps,linear_repeat,uv,layer+1,dx,dy));
}
fn terrain_detail(uv:vec2f,layer:i32,dx:vec2f,dy:vec2f)->f32{
    let span=max(dot(dx,dx),dot(dy,dy));
    if(f.detail_layers>=4. && span<.000004){
        let detail=textureSampleGrad(detail_maps,linear_repeat,uv,3,dx,dy).rgb;
        let fade=1.-smoothstep(.00000025,.000004,span);
        return max(.15,1.+(detail[layer/3]*2.-1.)*1.18*fade);
    }
    return 1.;
}
fn grain_scan(uv:vec2f,layer:i32,dx:vec2f,dy:vec2f)->vec4f{
    let grain=textureSampleGrad(maps,linear_repeat,uv,layer+2,dx,dy);
    return vec4f(grain.xy*2.-1.,grain.z*2.*terrain_detail(uv,layer,dx,dy),grain.a);
}
struct SurfacePatches {
    a:vec2f, b:vec2f, c:vec2f, weights:vec3f,
}
fn patch_offset(cell:vec2f)->vec2f{
    return vec2f(hash(cell),hash(cell.yx+vec2f(17.3,49.1)));
}
fn surface_patches(uv:vec2f)->SurfacePatches{
    let grid=mat2x2f(.93,.34,-.76,.79)*uv*1.63;
    let cell=floor(grid);
    let local=fract(grid);
    let upper=local.x+local.y>1.;
    let pair=select(local,1.-local,upper);
    let corner=select(cell,cell+1.,upper);
    let step=select(1.,-1.,upper);
    let w=vec3f(1.-pair.x-pair.y,pair);
    return SurfacePatches(uv+patch_offset(corner),uv+patch_offset(corner+vec2f(step,0.)),
        uv+patch_offset(corner+vec2f(0.,step)),w*w/dot(w,w));
}
fn scattered_scan(uv:vec2f,layer:i32,dx:vec2f,dy:vec2f)->vec4f{
    let patches=surface_patches(uv);
    let w=patches.weights;
    return grain_scan(patches.a,layer,dx,dy)*w.x+grain_scan(patches.b,layer,dx,dy)*w.y
        +grain_scan(patches.c,layer,dx,dy)*w.z;
}
fn bump_at(uv:vec2f,layer:i32,dx:vec2f,dy:vec2f)->vec2f{
    return textureSampleGrad(maps,linear_repeat,uv,layer+1,dx,dy).xy*2.-1.;
}
fn detail_scan(uv:vec2f,layer:i32,dx:vec2f,dy:vec2f,span:f32)->vec3f{
    return textureSampleGrad(maps,linear_repeat,uv/span,layer,dx/span,dy/span).rgb*2.-1.;
}
fn land_light(color:vec3f,n:vec3f,beam:f32,y:f32)->vec3f{
    let fill=vec3f(.29,.40,.56)*(.42+.58*n.y)*sky_fill(n,y);
    return color*(fill+vec3f(2.35,1.8,1.22)*sun_at(y)*saturate(dot(n,f.key.xyz))*beam);
}

fn sunlight_brdf(base:vec3f,normal:vec3f,view:vec3f,rough:f32,metal:f32,nl:f32,sun:vec3f)->vec3f{
    let half_dir=normalize(view+f.key.xyz);
    let nv=max(.01,dot(normal,view));
    let nh=saturate(dot(normal,half_dir));
    // GGX distribution, Schlick Fresnel and Smith masking.
    let a2=pow(rough,4.);
    let den=nh*nh*(a2-1.)+1.;
    let distribution=a2/(3.14159*den*den);
    let k=(rough+1.)*(rough+1.)*.125;
    let masking=.25/((nl*(1.-k)+k)*(nv*(1.-k)+k));
    let f0=mix(vec3f(.04),base,metal);
    let fresnel=f0+(1.-f0)*pow(1.-saturate(dot(view,half_dir)),5.);
    let diffuse=(1.-fresnel)*(1.-metal)*base;
    return vec3f(2.45,1.87,1.4)*sun*nl*(diffuse+distribution*masking*fresnel*smoothstep(0.,.3,nv));
}
struct Varyings{
    @builtin(position) clip:vec4f,
    @location(0) world:vec3f,
    @location(1) normal:vec3f,
    @location(2) @interpolate(flat) color:vec4f,
    @location(3) local:vec3f,
    @location(4) uv:vec2f,
    @location(5) tangent:vec4f,
    @location(6) @interpolate(flat) params:vec3f
}
fn rotate(v:vec3f, axis:vec3f, angle:f32)->vec3f {
    return v*cos(angle) + cross(axis,v)*sin(angle) + axis*dot(axis,v)*(1.-cos(angle));
}
fn micro_surface(layer:i32,uv:vec2f,dx:vec2f,dy:vec2f)->vec3f{
    let span=max(dot(dx,dx),dot(dy,dy));
    if(span>=.0025){return vec3f(0.);}
    let packed=textureSampleGrad(maps,linear_repeat,uv,layer,dx,dy).rgb;
    return (packed*2.-1.)*(1.-smoothstep(.0001,.0025,span));
}

fn subject_shadow(p:vec3f)->f32 {
    let light=light_space(p-f.model[3].xyz);
    if(max(abs(light.x),abs(light.y))>1. || light.z<0. || light.z>76.){return 1.;}
    let uv=.5+light.xy*vec2f(.5,-.5);
    let size=.55/1024.;
    let z=min(1.,light.z-.0012);
    if(light.z>1.){
        let radius=(light.z-.5)*24.*.00465/22.;
        var light_sum=0.;
        for(var i=0.;i<12.;i+=1.){
            let angle=i*2.399963;
            let offset=vec2f(cos(angle),sin(angle))*sqrt((i+.5)/12.)*radius;
            light_sum+=textureSampleCompareLevel(subject_depth,shadow_filter,uv+offset,z);
        }
        return mix(light_sum/12.,1.,smoothstep(22.,76.,light.z));
    }
    let a=vec2f(size,size);
    let b=vec2f(size,-size);
    let lit=.25*(textureSampleCompareLevel(subject_depth,shadow_filter,uv+a,z)
        +textureSampleCompareLevel(subject_depth,shadow_filter,uv-a,z)
        +textureSampleCompareLevel(subject_depth,shadow_filter,uv+b,z)
        +textureSampleCompareLevel(subject_depth,shadow_filter,uv-b,z));
    return lit;
}
