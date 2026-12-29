@group(0) @binding(19) var probe_out:texture_storage_2d<rgba16float,write>;
@group(0) @binding(20) var elevation:texture_2d<f32>;
@group(0) @binding(21) var surroundings:texture_2d<f32>;
@group(0) @binding(22) var finer:texture_2d<f32>;
@group(0) @binding(23) var coarser:texture_storage_2d<rgba16float,write>;
@group(0) @binding(25) var sky_out:texture_storage_2d<rgba16float,write>;
@group(0) @binding(26) var reflected_clouds:texture_2d<f32>;
@group(0) @binding(51) var projected_out:texture_storage_2d<rgba16float,write>;
@group(0) @binding(52) var projected:texture_2d<f32>;

fn reflected_position(p:vec3f)->vec3f{
    return vec3f(p.x,2.*f.trace_target.z-p.y,p.z);
}

@compute @workgroup_size(8,8)
fn trace_plane(@builtin(global_invocation_id) id:vec3u){
    let uv=(vec2f(id.xy)+.5)/f.trace_target.xy;
    let clip=f.trace_region.xy+uv*f.trace_region.zw;
    let ray=normalize(f.look.xyz+clip.x*f.right.xyz+clip.y*f.up.xyz);
    let d=vec3f(ray.x,-ray.y,ray.z);
    var radiance=vec4f(0.);
    if(d.y>.0001){
        let start=reflected_position(f.eye.xyz);
        let p=start+d*((f.trace_target.z-start.y)/d.y);
        radiance=trace_radiance(p,d);
    }
    textureStore(projected_out,id.xy,radiance);
}

fn projected_radiance(p:vec3f,r:vec3f,rough:f32,background:vec3f)->vec3f{
    if(f.trace_target.x==0. || r.y<=0.){return background;}
    let delta=f.model[3].xyz-p;
    let t=dot(delta,r);
    if(t<=0. || t>58.){return background;}
    let clip=f.vp*vec4f(reflected_position(p+t*r),1.);
    if(clip.w<=0.){return background;}
    let uv=(clip.xy/clip.w-f.trace_region.xy)/f.trace_region.zw;
    if(any(uv<=vec2f(0.)) || any(uv>=vec2f(1.))){return background;}
    let height=f.trace_target.y/(length(f.up.xyz)*f.trace_region.w);
    let level=clamp(log2(max(1.,rough*rough*t*height*.47/clip.w)),0.,5.);
    let size=f.trace_target.xy;
    let inset=vec2f(.5*exp2(ceil(level)));
    let texel=clamp(uv*size,inset,size-inset);
    let light=textureSampleLevel(projected,linear_repeat,texel/vec2f(textureDimensions(projected)),level);
    let edge=min(uv,1.-uv);
    let fade=smoothstep(0.,.045,min(edge.x,edge.y))*(1.-smoothstep(32.,58.,t));
    return background+fade*(light.rgb-light.a*background);
}

@compute @workgroup_size(8,8)
fn prefilter(@builtin(global_invocation_id) id:vec3u){
    if(any(id.xy>=textureDimensions(coarser))){return;}
    let p=vec2i(id.xy)*2;
    let rgb=textureLoad(finer,p,0)+textureLoad(finer,p+vec2i(1,0),0)
           +textureLoad(finer,p+vec2i(0,1),0)+textureLoad(finer,p+vec2i(1,1),0);
    textureStore(coarser,id.xy,rgb*.25);
}

fn reflected_air(origin:vec3f,d:vec3f,limit:f32,background:vec3f,steps:f32,travel:f32)->vec3f{
    let ends=(vec2f(base,base+column_height)-origin.y)/select(d.y,.0001,abs(d.y)<.0001);
    let start=max(0.,min(ends.x,ends.y));
    let stop=min(limit,max(ends.x,ends.y));
    if(start>=stop || steps==0.){return background;}
    let mu=dot(d,f.key.xyz);
    let step=(stop-start)/steps;
    var light=vec3f(0.);
    var trans=1.;
    let eye=moving(origin);
    for(var i=0;i<i32(steps);i++){
        let t=start+(f32(i)+.5)*step;
        let p=eye+t*d;
        let h=(p.y-base)/thickness;
        let density=cloud_lod(p,h,t+travel);
        if(density<.0001){continue;}
        let opacity=1.-exp(-cloud_extinction*density*step);
        let visibility=illumination(p);
        var lit:vec3f;
        if(f.epic>0. && t+travel<9000.){
            lit=cloud_light(p,h,visibility,1.,mu,density,t+travel);
        }else{
            lit=scatter_cloud(h,visibility,1.,mu,.29+.61*visibility.y,visibility.x,visibility.y);
        }
        light+=trans*opacity*mix(lit,mist_light(),smoothstep(6000.,26000.,t)*.64);
        trans*=1.-opacity;
        if(trans<.015){break;}
    }
    return light+trans*background;
}

fn reflected_sky(d:vec3f,water:vec3f,distance_m:f32,clear:vec3f)->vec3f{
    let center=base+.26*thickness;
    let forward=f.look.xyz-f.temporal.w*(f.right.xyz*f.temporal.y+f.up.xyz*f.temporal.z);
    let ray=vec3f(d.x,-d.y*(center+f.eye.y)/(center-f.eye.y),d.z);
    let projected=ray/max(.001,dot(ray,forward));
    let clip=vec2f(dot(projected,f.right.xyz)/dot(f.right.xyz,f.right.xyz),
                   dot(projected,f.up.xyz)/dot(f.up.xyz,f.up.xyz))/f.temporal.w;
    let border=max(abs(clip.x),abs(clip.y));
    let weight=(1.-smoothstep(.89,.999,border))*(1.-smoothstep(100.,360.,-f.eye.y));
    var screen=clear;
    if(weight>0.){
        let size=vec3f(textureDimensions(air));
        let uv=(.5+vec2f(.5,-.5)*clip)*f.cloud_size;
        let at=clamp(uv,vec2f(.5),f.cloud_size-.5)/size.xy;
        let volume=textureSampleLevel(air,linear_repeat,vec3f(at,1.-.5/size.z),0.);
        screen=volume.rgb+volume.a*clear;
        if(weight>=1.){return screen;}
    }
    let steps=ceil(f.reflection_steps*mix(.84,.38,smoothstep(600.,4800.,distance_m)));
    let sky_light=reflected_air(water,d,far_air,clear,steps,distance_m);
    return mix(sky_light,screen,weight);
}

@compute @workgroup_size(8,8)
fn reflect_clouds(@builtin(global_invocation_id) id:vec3u){
    let uv=(vec2f(id.xy)+.5)/(f.mirror_size*.25);
    let clip=uv*vec2f(2.,-2.)+vec2f(-1.,1.);
    let d=normalize(f.look.xyz+clip.x*f.right.xyz+clip.y*f.up.xyz);
    var color=mist_light();
    if(d.y>.002){
        let distance_m=-f.eye.y/d.y;
        let water=f.eye.xyz+d*distance_m;
        let clear=min(sky(d),vec3f(1.45,1.32,1.22));
        color=clear;
        if(distance_m<6000.){
            let clouds=reflected_sky(d,water,distance_m,clear);
            color=mix(clouds,clear,smoothstep(2800.,6000.,distance_m));
        }
    }
    textureStore(sky_out,id.xy,vec4f(color,0.));
}

@fragment fn reflection_sky(v:Ray)->@location(0) vec4f{
    return mirror_background(v.pos.xy);
}

fn mirror_background(pixel:vec2f)->vec4f{
    let texel=clamp(pixel*.25,vec2f(.5),f.mirror_size*.25-.5);
    return textureSampleLevel(reflected_clouds,linear_repeat,texel/vec2f(textureDimensions(reflected_clouds)),0.);
}

fn probe_height(p:vec2f)->f32{
    let packed=textureSampleLevel(elevation,linear_repeat,p/period+.50048828125,0.).rg;
    return max(0.,dot(packed,vec2f(1.,256.))*(255./16.)-subsidence(p));
}

@compute @workgroup_size(8,8)
fn capture_environment(@builtin(global_invocation_id) cell:vec3u){
    let id=vec2u(cell.x,cell.y*u32(f.probe_stride)+u32(f.probe_phase));
    if(id.y>=textureDimensions(probe_out).y){return;}
    let pixel=(vec2f(id.xy)+.5)/vec2f(textureDimensions(probe_out));
    let angle=(pixel-.5)*vec2f(6.2831853,3.14159265);
    let d=vec3f(sin(angle.x)*cos(angle.y),sin(angle.y),cos(angle.x)*cos(angle.y));
    let origin=f.model[3].xyz;
    var limit=32000.;
    var background=min(distant_sky(d),vec3f(2.));
    if(d.y<0.){
        limit=min(limit,origin.y/(-d.y));
        let surface_light=direct_light(origin+limit*d);
        let ocean_color=vec3f(.009,.104,.148)*(.34*skylight(0.)+.66*surface_light*f.light.rgb);
        background=mix(ocean_color,background,max(stratosphere(),pow(1.+d.y,5.)));
    }
    var distance_m=4.;
    for(var i=0;i<60;i++){
        if(distance_m>min(7200.,limit)){break;}
        let p=origin+d*distance_m;
        if(p.y>2050. && d.y>=0.){break;}
        let clearance=p.y-probe_height(p.xz);
        if(clearance<=0.){
            let dx=vec2f(25.,0.);
            let n=normalize(vec3f(probe_height(p.xz-dx)-probe_height(p.xz+dx),50.,
                                probe_height(p.xz-dx.yx)-probe_height(p.xz+dx.yx)));
            let color=land_light(biomes(p,n,habitat_at(p.xz)).base,n,direct_light(p),p.y);
            background=mix(color,mist_light(),1.-exp(-distance_m*.00018));
            limit=distance_m;
            break;
        }
        distance_m+=clamp(clearance*.45,9.,310.);
    }
    let radiance=reflected_air(origin,d,limit,background,f.reflection_steps,0.);
    textureStore(probe_out,id.xy,vec4f(radiance,1.));
}

fn environment_light(r:vec3f,roughness:f32)->vec3f{
    let uv=vec2f(atan2(r.x,r.z)*.15915494,asin(clamp(r.y,-1.,1.))*.31830989)+.5;
    let level=clamp(log2(1.+60.*roughness*roughness),0.,5.);
    let margin=exp2(ceil(level))*.5/f32(textureDimensions(surroundings).y);
    return textureSampleLevel(surroundings,linear_repeat,vec2f(uv.x,clamp(uv.y,margin,1.-margin)),level).rgb;
}

fn planar_reflection(d:vec3f,r:vec3f,footprint:f32,depth:f32,dist:f32,rough_sea:f32)->vec4f{
    let ceiling=vec3f(1.45,1.32,1.22);
    let unresolved=max(smoothstep(1400.,6000.,dist),smoothstep(3.,23.,footprint));
    if(f.mirror_size.x==0. || unresolved>=1.){return vec4f(min(sky(r),ceiling),0.);}
    let up=vec3f(0.,1.,0.);
    let distance_lod=smoothstep(350.,8000.,dist);
    let distortion=mix(.58,.43,smoothstep(25.,105.,dist))*(1.-.54*distance_lod);
    let bent=mix(d,reflect(r,up),distortion*mix(.36,1.,smoothstep(.1,11.,depth)));
    let forward=f.look.xyz-f.right.xyz*f.temporal.y-f.up.xyz*f.temporal.z;
    let projected=bent/max(.01,dot(bent,forward));
    let ndc=vec2f(dot(projected,f.right.xyz)/dot(f.right.xyz,f.right.xyz),
                  dot(projected,f.up.xyz)/dot(f.up.xyz,f.up.xyz))-f.mirror_shift;
    let offset=ndc*vec2f(.5,-.5)*f.temporal.w;
    let excess=max(abs(offset)-.44,vec2f(0.));
    let uv=.5+sign(offset)*(min(abs(offset),vec2f(.44))+.06*excess/(.06+excess));
    let fade=max(unresolved,smoothstep(.01,.15,max(excess.x,excess.y)));
    let roughness=.32+1.25*rough_sea+.7*smoothstep(.02,.19,distance(r,reflect(d,up)));
    let scale=f.mirror_size.y/f32(textureDimensions(mirror).y);
    let level=clamp(roughness+log2(1.+footprint*.73)+1.48*distance_lod+log2(scale),0.,5.);
    let inset=vec2f(.5*exp2(ceil(level)));
    let texel=clamp(uv*f.mirror_size,inset,f.mirror_size-inset);
    let reflected=textureSampleLevel(mirror,linear_repeat,texel/vec2f(textureDimensions(mirror)),level);
    if(fade<=0.){return reflected;}
    return mix(reflected,vec4f(min(sky(r),ceiling),0.),fade);
}
