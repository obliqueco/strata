fn under_cloud(y:f32)->f32{
    return 1.-smoothstep(base+.2*thickness,base+.85*thickness,y);
}

// How much of the daylight the clouds overhead take away. Above them, none.
fn gloom(y:f32)->f32{
    let cell=f.front.x*f.sky.y*(1.-smoothstep(950.,4800.,y));
    let opening=smoothstep(0.,.5,f.front.y)*(1.-smoothstep(0.,.32,f.sky.y));
    return max(f.sky.x*f.sky.x*(1.-.85*opening)*under_cloud(y),cell);
}

// Scales every ambient light. Overcast light is dimmer and less blue.
fn skylight(y:f32)->vec3f{
    return f.ambient.rgb*mix(vec3f(1.),mix(vec3f(.36,.335,.31),vec3f(.8),f.light.w),gloom(y))
        +vec3f(1.5,1.75,2.2)*f.storm.x*(.04+.96*f.sky.y)*(.2+.8*under_cloud(y));
}

fn mist_light()->vec3f{
    return mist*skylight(f.eye.y);
}

fn surface_rain(p:vec2f)->vec2f{
    if(f.sky.z<=0.){return vec2f(0.);}
    let trail=f.front.zw*32.;
    let q=p-f.drift;
    let rain=rain_field(q);
    return vec2f(f.sky.z*max(rain,.78*rain_field(q+trail)),rain);
}

fn wetness(p:vec2f)->f32{
    return surface_rain(p).x;
}

// Expanding rings where drops land, as a surface gradient.
fn ripples(p:vec2f,footprint:f32,rain:f32)->vec2f{
    let detail=f.front.y*rain*(1.-smoothstep(.02,.16,footprint));
    if(detail<=0.){return vec2f(0.);}
    var slope=vec2f(0.);
    for(var i=0;i<3;i++){
        let count=round((1.7+.6*f32(i))*period);
        let q=p*(count/period)+f32(i)*vec2f(17.3,9.1);
        let cell=floor(q)-floor(q/count)*count;
        let beat=f.eye.w*1.6+hash(cell)*7.;
        let turn=floor(beat);
        let age=fract(beat);
        let at=vec2f(hash(cell+turn*3.7),hash(cell.yx+turn*5.3+31.))*.5+.25;
        let d=fract(q)-at;
        let r=length(d);
        let ring=(r-age*.42)*34.;
        slope+=d/max(.001,r)*sin(ring)*exp(-.22*ring*ring)*(1.-age)*step(r,.48);
    }
    return slope*detail*.34;
}

// Rain darkens the ground as a film and gathers in shallow pools where it is
// level. Only pavement and pools mirror much of the sky.
fn wet_ground(color:vec3f,world:vec3f,n:vec3f,view:vec3f,footprint:f32,paved:f32,rain:vec2f)->vec3f{
    let water=rain.x;
    if(water<=0.){return color;}
    let level=smoothstep(.96,.999,n.y);
    let damp=color*mix(vec3f(1.),vec3f(.61,.64,.69),water*(.56+.44*paved));
    if(max(level,paved)==0.){return damp;}
    let q=world.xz+f.region;
    let pools=.66*noise(q*.083)+.34*noise(q*.37);
    let coverage=pools+water*(.3+.29*paved);
    let puddle=level*smoothstep(.91,1.16,coverage);
    let film=water*mix(.07*puddle,.32+.68*puddle,paved);
    if(film<.002){return damp;}
    let ripple=ripples(world.xz,footprint,rain.y);
    let drift=textureSampleLevel(maps,linear_repeat,q*.125,12,log2(max(1.,128.*footprint))).xy-.5;
    let tilt=ripple*(.31+.69*puddle)+drift*mix(.17,.024,puddle);
    let normal=normalize(mix(n,vec3f(0.,1.,0.),puddle)+vec3f(tilt.x,0.,tilt.y));
    let r=reflect(-view,normal);
    let rough=mix(.45,.085,puddle);
    let sky_light=material_mirror(world,vec3f(r.x,abs(r.y),r.z),rough,environment_light(vec3f(r.x,abs(r.y),r.z),rough));
    let fresnel=.02+.98*pow(1.-saturate(dot(view,normal)),5.);
    return mix(damp,sky_light,saturate(fresnel*film));
}

struct Drop{
    @builtin(position) pos:vec4f,
    @location(0) across:vec2f,
    @location(1) @interpolate(flat) depth:f32,
    @location(2) @interpolate(flat) color:vec4f,
}

// Every drop is computed from its index, so rain needs no buffers. Two boxes
// wrap around the camera: a small one for detail and a large one for depth.
@vertex fn rain_bounds(@builtin(vertex_index) i:u32,@builtin(instance_index) id:u32)->Drop{
    var out:Drop;
    out.pos=vec4f(-2.,-2.,0.,1.);
    let large=id%5u>1u;
    let size=select(32.,64.,large);
    let seed=lattice(vec3i(i32(id),7,3),1048576);
    let drop=lattice(vec3i(i32(id),41,13),1048576);
    let fall=select(.75,1.,large || drop.z>.55);
    let gust=vec2f(sin(17.*seed.x+f.eye.w*2.1),cos(23.*seed.z+f.eye.w*1.8));
    let offset=vec3f(.12*gust.x,f.fallen.y*(fall-1.),.12*gust.y);
    let p=(fract(seed+(f.fallen.xyz+offset-f.eye.xyz)/size)-.5)*size;
    let velocity=f.rainfall.xyz+vec3f(.25*gust.y,9.*(1.-fall),-.22*gust.x);
    let speed=length(velocity);
    let exposure=mix(.012,.004,smoothstep(20.,175.,speed))*(.64+.8*drop.y);
    let streak=velocity*min(exposure,.058*length(p)/max(.1,speed));
    let a=f.vp*vec4f(f.eye.xyz+p-.5*streak,1.);
    let b=f.vp*vec4f(f.eye.xyz+p+.5*streak,1.);
    let near=min(a.w,b.w);
    if(near<.6){return out;}
    let area=vec2f(f.right.w,f.up.w);
    let from_px=a.xy/a.w*area;
    let to_px=b.xy/b.w*area;
    let along=to_px-from_px;
    let side=vec2f(-along.y,along.x)/max(.001,length(along));
    let q=corner(i);
    let end=select(a,b,q.x>0.);
    let distance_m=length(p);
    let width=(.0024+.0055*drop.x*drop.x)*area.y/(length(f.up.xyz)*distance_m);
    let half_px=clamp(width,1.45,3.5);
    out.pos=vec4f(end.xy/end.w+side*q.y*half_px/area,0.,1.);
    out.across=q;
    out.depth=.5*(a.w+b.w);
    let edge=1.-smoothstep(.36*size,.5*size,distance_m);
    let alpha=edge*smoothstep(.9,3.8,distance_m)*clamp(width/half_px,.21,1.);
    let light=sqrt(skylight(f.eye.y+p.y)*vec3f(1.12,1.29,1.48))+.34*local_light(f.eye.xyz+p,-normalize(p));
    let intensity=(.34+.46*drop.z)*mix(1.,.78,smoothstep(18.,115.,speed));
    out.color=vec4f(min(light,vec3f(1.)),intensity*alpha*under_cloud(f.eye.y+p.y));
    return out;
}

// Drawn after temporal filtering, which would smear or erase thin streaks.
@fragment fn rain(v:Drop)->@location(0) vec4f{
    let scale=vec2f(f.right.w,f.up.w)/vec2f(textureDimensions(motion));
    let solid=abs(textureLoad(motion,vec2i(v.pos.xy*scale),0).x);
    if(solid>0. && solid<v.depth){discard;}
    let tip=smoothstep(-1.,.54,v.across.x)*(1.-smoothstep(.5,1.,v.across.x));
    let alpha=v.color.a*exp(-3.5*v.across.y*v.across.y)*(.45*(1.-v.across.x*v.across.x)+.75*tip);
    return vec4f(v.color.rgb*alpha,alpha);
}

struct Spark{
    @builtin(position) pos:vec4f,
    @location(0) @interpolate(linear) across:f32,
    @location(1) @interpolate(flat) power:vec2f,
}

fn wander(s:f32,seed:f32)->vec2f{
    let q=vec2f(seed*91.7,seed*37.1);
    let broad=vec2f(noise(vec2f(s*3.,q.x)),noise(vec2f(s*3.,q.y)))-.5;
    let fine=vec2f(noise(vec2f(s*11.,q.y+5.)),noise(vec2f(s*11.,q.x+9.)))-.5;
    let sharp=vec2f(noise(vec2f(s*34.,q.x+3.)),noise(vec2f(s*34.,q.y+7.)))-.5;
    return 620.*broad+190.*fine+62.*sharp;
}

// The channel, then branches that leave it and die out in the air.
fn channel(s:f32,branch:u32)->vec3f{
    let top=f.bolt.xyz;
    let seed=f.storm.z;
    let height=top.y-f.storm.w;
    let root=wander(0.,seed);
    if(branch==0u){
        let w=wander(s,seed)-root;
        return top+vec3f(w.x,-s*height,w.y);
    }
    let k=f32(branch);
    let start=.12+.15*k+.08*hash(vec2f(k,seed*50.));
    let w=wander(start,seed)-root;
    let angle=6.28*hash(vec2f(seed*70.,k+4.));
    let reach=height*(.24+.2*hash(vec2f(k,seed*20.)));
    let jag=wander(s,seed+.13*k)-wander(0.,seed+.13*k);
    return top+vec3f(w.x,-start*height,w.y)
        +vec3f(.8*cos(angle)*s*reach,-s*reach,.8*sin(angle)*s*reach)+.28*vec3f(jag.x,0.,jag.y);
}

@vertex fn bolt_bounds(@builtin(vertex_index) i:u32,@builtin(instance_index) id:u32)->Spark{
    let branch=select(0u,1u+(id-40u)/14u,id>=40u);
    let count=select(14.,40.,branch==0u);
    let piece=f32(select(id,(id-40u)%14u,branch>0u));
    let a=f.vp*vec4f(channel(piece/count,branch),1.);
    let b=f.vp*vec4f(channel((piece+1.)/count,branch),1.);
    if(min(a.w,b.w)<=1.){return Spark(vec4f(0.,0.,2.,1.),0.,vec2f(0.));}
    let area=vec2f(f.right.w,f.up.w);
    let along=b.xy/b.w*area-a.xy/a.w*area;
    let side=vec2f(-along.y,along.x)/max(.001,length(along));
    let q=corner(i);
    let end=select(a,b,q.x>0.);
    let s=(piece+.5+.5*q.x)/count;
    let width=max(3.5,area.y/(length(f.up.xyz)*end.w)*14.)*select(.55*(1.-.7*s),1.,branch==0u);
    let clip=vec4f(end.xy+side*q.y*width/area*end.w,end.zw);
    return Spark(clip,q.y,vec2f(f.storm.x*select(.4,1.,branch==0u),end.w));
}

@fragment fn bolt(v:Spark)->@location(0) vec4f{
    let uv=v.pos.xy/vec2f(f.right.w,f.up.w);
    let core=exp(-28.*v.across*v.across)+.1*exp(-3.*v.across*v.across)*(1.-v.across*v.across);
    let clear=sqrt(medium(uv,min(far_air,v.power.y)).a);
    return vec4f(vec3f(30.,34.,48.)*core*v.power.x*clear,0.);
}
