struct ObjectData {
    model:mat4x4f,
    color:vec4f,
    surface:vec4f,
}
struct SceneData {
    objects:array<ObjectData,64>,
}

fn local_light(p:vec3f,n:vec3f)->vec3f{
    return vec3f(0.);
}

fn light_shafts(uv:vec2f,dist:f32)->vec3f{
    return vec3f(0.);
}

fn disturb_tree(point:vec3f,color:vec3f,origin:vec3f,seed:f32)->Crown{
    return Crown(point,color,0.);
}

fn ground_clearance(p:vec2f)->f32{
    return 100.;
}

fn cut_grass(root:vec3f,seed:f32)->bool{
    return false;
}

fn light_space(p:vec3f)->vec3f{
    let x=normalize(cross(f.key.xyz,vec3f(0,1,0)));
    let y=cross(x,f.key.xyz);
    return vec3f(dot(p,x)/11.,dot(p,y)/11.,.5-dot(p,f.key.xyz)/24.);
}

@vertex fn cast_shadow(@location(0) p:vec3f,@builtin(instance_index) i:u32)->@builtin(position) vec4f{
    let world=f.scene.objects[i].model*vec4f(p,1.);
    return vec4f(light_space(world.xyz-f.model[3].xyz),1.);
}

fn water_shadow(p:vec3f)->f32{
    return subject_shadow(p);
}

fn water_interaction(color:vec3f,point:vec3f,depth:f32,w:vec2f,light:f32)->vec3f{
    return color;
}

fn material_mirror(p:vec3f,r:vec3f,rough:f32,sky_light:vec3f)->vec3f{
    return projected_radiance(p,r,rough,sky_light);
}

fn shade_ground(v:Ground,dist:f32)->vec3f{
    let radius=distance(f.eye.xz,v.world.xz);
    let n=normalize(v.normal);
    let dx=dpdx(v.local);
    let dy=dpdy(v.local);
    let footprint=max(length(dx),length(dy));
    if(radius>=7440. || v.world.y<0.){discard;}
    let far=smoothstep(1600.,3650.,dist/f.scenery_scale);
    if(far==1.){return ridge_light(v.world,radius,footprint);}
    let light=direct_light(v.world)*subject_shadow(v.world);
    let view=normalize(f.eye.xyz-v.world);
    var rgb=landscape(v.local,n,view,dist,light,dx,dy,v.habitat,v.horizon);
    if(f.sky.z>0.){rgb=wet_ground(rgb,v.world,n,view,footprint,0.,surface_rain(v.world.xz));}
    if(far>0.){rgb=mix(rgb,ridge_light(v.world,radius,footprint),far);}
    return rgb;
}

@vertex fn geometry(@location(0) p:vec3f,@location(1) n:vec3f,@location(2) color:vec4f,
                    @location(3) uv:vec2f,@builtin(instance_index) index:u32)->Varyings{
    let object=f.scene.objects[index];
    let world=object.model*vec4f(p,1.);
    let basis=mat3x3f(object.model[0].xyz,object.model[1].xyz,object.model[2].xyz);
    let tint=vec4f(color.rgb*object.color.rgb,f32(index));
    return Varyings(f.vp*world,world.xyz,basis*n,tint,p,uv,vec4f(0.),object.surface.xyz);
}

fn trace_radiance(p:vec3f,direction:vec3f)->vec4f{
    var hit=RayHit(80.,NO_HIT,vec2f(0.));
    var nearest=0u;
    for(var i=0u;i<64u;i++){
        let instance=f.scene.objects[i];
        let radius=instance.surface.w;
        if(radius<=0.){break;}
        let delta=p-instance.model[3].xyz;
        let closest=delta+direction*clamp(-dot(direction,delta),0.,hit.distance_m);
        if(dot(closest,closest)>radius*radius){continue;}
        let inverse=transpose(mat3x3f(instance.model[0].xyz,instance.model[1].xyz,instance.model[2].xyz));
        let next=trace_from(u32(instance.color.a),inverse*delta,inverse*direction,.005,hit);
        if(next.distance_m<hit.distance_m){
            hit=next;
            nearest=i;
        }
    }
    if(hit.triangle==NO_HIT){return vec4f(0.);}
    let object=f.scene.objects[nearest];
    let basis=mat3x3f(object.model[0].xyz,object.model[1].xyz,object.model[2].xyz);
    let triangle=trace_triangles[hit.triangle];
    let normal=faceForward(basis*triangle.normal,direction,basis*triangle.normal);
    let color=unpack4x8unorm(triangle.material).rgb*object.color.rgb;
    let world=p+direction*hit.distance_m;
    let sun=direct_light(world);
    let lit=land_light(color,normal,sun,world.y);
    let sky=environment_light(reflect(direction,normal),object.surface.x);
    let metal=color*(sky+.035*skylight(world.y));
    return vec4f(mix(lit,metal,object.surface.y)+color*object.surface.z,1.);
}

fn shade_object(v:Varyings)->vec3f{
    let view=normalize(f.eye.xyz-v.world);
    let n=normalize(faceForward(v.normal,-view,v.normal));
    let reflection_dir=reflect(-view,n);
    let rough=clamp(v.params.x,.055,1.);
    let metal=saturate(v.params.y);
    var env=environment_light(reflection_dir,rough);
    if(f.trace>0. && rough<.65){
        let reflected=trace_radiance(v.world+n*.012,reflection_dir);
        env=mix(env,reflected.rgb,reflected.a*(1.-smoothstep(.23,.65,rough)));
    }
    let paint=v.color.rgb;
    let edge=pow(1.-saturate(dot(n,view)),5.);
    let f0=mix(vec3f(.04),paint,metal);
    let fresnel=mix(f0,max(f0,vec3f(1.-rough)),edge);
    let fill=sky_fill(n,v.world.y)*vec3f(.28,.39,.56)*(.64+.36*n.y);
    let ambient=paint*(1.-metal)*(1.-fresnel)*fill;
    let beam=direct_light(v.world)*subject_shadow(v.world+.03*n);
    let sun=sunlight_brdf(paint,n,view,rough,metal,saturate(dot(n,f.key.xyz)),sun_at(v.world.y));
    return ambient+env*fresnel+beam*sun+paint*v.params.z;
}

@fragment fn reflection(v:Varyings)->@location(0) vec4f{
    if(v.world.y<0.){discard;}
    return vec4f(shade_object(v),1.);
}

@fragment fn surface(v:Varyings)->ScenePixel{
    let dist=distance(v.world,f.eye.xyz);
    let col=composite(shade_object(v),v.clip.xy/vec2f(f.right.w,f.up.w),dist);
    return ScenePixel(vec4f(col,0.),select(1.,-1.,v.color.a==0.)/v.clip.w);
}
