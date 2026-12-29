struct WaterStep {
    origin:vec2f, shift:vec2f,
    end:vec2f, motion:vec2f,
    pressure:f32, radius:f32, impact:f32, dt:f32,
    jets:array<vec4f,2>,
}
@group(0) @binding(28) var water_read:texture_2d<f32>;
@group(0) @binding(29) var water_write:texture_storage_2d<rgba16float,write>;
@group(0) @binding(30) var<uniform> wave_step:WaterStep;

fn water_load(cell:vec2i)->vec4f {
    if(any(cell<vec2i(0)) || any(cell>=vec2i(textureDimensions(water_read)))){return vec4f(0);}
    return textureLoad(water_read,cell,0);
}

fn water_kick(cell:vec2f)->f32 {
    let delta=cell-wave_step.end;
    if(wave_step.impact>0.){
        if(dot(delta,delta)>625.){return 0.;}
        let radius=length(delta)/wave_step.radius;
        let rim=(radius-1.)*3.7;
        return wave_step.impact*24.*(exp(-rim*rim)-.96*exp(-radius*radius));
    }
    if(wave_step.pressure==0.){return 0.;}
    let span=length(wave_step.motion);
    let forward=wave_step.motion/max(.001,span);
    let along=dot(delta,forward);
    let across=dot(delta,vec2f(-forward.y,forward.x))/wave_step.radius;
    if(abs(across)>3. || along < -span-8. || along>8.){return 0.;}
    let weight=smoothstep(-8.,8.,along+span)-smoothstep(-8.,8.,along);
    let path=wave_step.origin+wave_step.end+along*forward;
    let eddy=sea_noise(path,vec2f(2949.))-.5;
    let width=1.+.42*eddy;
    let r2=across*across/(width*width);
    return wave_step.pressure*weight*(1.-.55*eddy)*(2.*r2-1.)*exp(-r2);
}

fn exhaust_wash(cell:vec2f,jet:vec4f,forward:vec2f,span:f32)->vec2f {
    if(jet.z<=0.){return vec2f(0.);}
    let delta=cell-jet.xy;
    let trail=-dot(delta,forward);
    let side=dot(delta,vec2f(-forward.y,forward.x));
    if(trail < -6. || trail>span+14. || abs(side)>10.){return vec2f(0.);}
    let sweep=smoothstep(-4.,8.,trail)-smoothstep(-4.,8.,trail-span);
    let eddy=sea_noise(wave_step.origin+cell,vec2f(4701.))-.5;
    let width=jet.w+.21*max(0.,trail)+.6*eddy;
    let r=side/width;
    let pressure=jet.z*sweep*(1.+.8*eddy);
    let rim=abs(r)-1.48;
    let foam=exp(-4.*rim*rim)+.09*exp(-r*r);
    return pressure*vec2f(2.2*(2.*r*r-1.)*exp(-r*r),.64*foam);
}

@compute @workgroup_size(8,8)
fn simulate_water(@builtin(global_invocation_id) id:vec3u) {
    let cell=vec2i(id.xy);
    let old=cell+vec2i(wave_step.shift);
    let size=vec2i(textureDimensions(water_read));
    let center=water_load(old);
    var wet=center.a;
    if(any(old<vec2i(0)) || any(old>=size)){
        let world=wave_step.origin+vec2f(cell);
        let depth=textureSampleLevel(relief,linear_repeat,world/period+.50048828125,0.).r*127.5-24.;
        wet=smoothstep(0.,3.,depth);
    }
    let edge=min(cell,size-1-cell);
    if(wet==0. || min(edge.x,edge.y)==0){
        textureStore(water_write,cell,vec4f(0.,0.,0.,wet));
        return;
    }
    let left=water_load(old-vec2i(1,0)).rg;
    let right=water_load(old+vec2i(1,0)).rg;
    let down=water_load(old-vec2i(0,1)).rg;
    let up=water_load(old+vec2i(0,1)).rg;
    let lap=left+right+down+up-4.*center.rg;
    let dt=wave_step.dt;
    var kick=water_kick(vec2f(cell));
    var spray=0.;
    if(wave_step.jets[0].z+wave_step.jets[1].z>0.){
        let span=length(wave_step.motion);
        let direction=wave_step.motion/max(.001,span);
        let wash=exhaust_wash(vec2f(cell),wave_step.jets[0],direction,span)
            +exhaust_wash(vec2f(cell),wave_step.jets[1],direction,span);
        kick+=wash.x;
        spray=wash.y;
    }
    let sponge=1.-smoothstep(0.,18.,f32(min(edge.x,edge.y)));
    let keep=wet*(1.-.38*sponge);
    let v=(center.g+dt*(81.*lap.x+1.35*lap.y-.8*center.g)+kick)*keep;
    let h=clamp((center.r+dt*v)*keep,-6.,6.);
    let slope=.5*length(vec2f(right.x-left.x,up.x-down.x));
    let breaking=smoothstep(.19,.8,slope+.035*abs(v));
    let aeration=max(breaking,.46*smoothstep(.05,.15,slope+.01*abs(v)));
    let foam=min(1.,max(center.b*(1.-dt*1.15),aeration)+spray)*keep;
    textureStore(water_write,cell,vec4f(h,v,foam,wet));
}

struct WaterVertex {
    @builtin(position) clip:vec4f,
    @location(0) world:vec3f,
    @location(1) state:vec3f,
}

@vertex fn water_grid(@builtin(vertex_index) index:u32)->WaterVertex {
    let width=textureDimensions(water_read).x;
    let side=width+64u;
    let grid=vec2f(vec2u(index%side,index/side))-.5*f32(side);
    let outer=max(abs(grid)-48.,vec2f(0.));
    let p=round(f.eye.xz)+grid+sign(grid)*((exp(.035*outer)-1.)/.035-outer);
    let swell=swell_surface(p);
    var world=vec3f(p.x,swell.height,p.y);
    var state=swell.state;
    if(f.water.z>0.){
        let cell=p-f.water.xy;
        let edge=min(cell,f32(width-1u)-cell);
        let fade=f.water.z*smoothstep(4.,60.,min(edge.x,edge.y));
        if(fade>0.){
            let uv=(cell+.5)/f32(width);
            let dx=vec2f(1./f32(width),0.);
            let center=textureSampleLevel(water_read,linear_repeat,uv,0.);
            let slope=.5*vec2f(
                textureSampleLevel(water_read,linear_repeat,uv-dx,0.).r-textureSampleLevel(water_read,linear_repeat,uv+dx,0.).r,
                textureSampleLevel(water_read,linear_repeat,uv-dx.yx,0.).r-textureSampleLevel(water_read,linear_repeat,uv+dx.yx,0.).r
            );
            world.y+=center.r*fade;
            state+=vec3f(slope,center.b)*fade;
        }
    }
    return WaterVertex(f.vp*vec4f(world,1.),world,state);
}

@fragment fn water_fragment(v:WaterVertex)->ScenePixel {
    let ray=v.world-f.eye.xyz;
    let uv=v.clip.xy/vec2f(f.right.w,f.up.w);
    let rgb=sea_color(normalize(ray),length(ray),v.world,v.state);
    return ScenePixel(vec4f(composite(rgb,uv,length(ray)),0.),1./v.clip.w);
}
