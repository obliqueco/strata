struct Crown {
    position:vec3f, tint:vec3f, heat:f32,
}
@group(0) @binding(38) var crowns:texture_2d_array<f32>;

struct Leaf {
    @builtin(position) clip:vec4f,
    @location(0) uv:vec2f,
    @location(1) world:vec3f,
    @location(2) tint:vec3f,
    @location(3) @interpolate(flat) layer:i32,
    @location(4) @interpolate(flat) lighting:vec3f,
    @location(5) @interpolate(flat) heat:f32,
}

fn scenery_root(root:vec4f)->vec3f{
    let shift=round((f.eye.xz-root.xz)/period)*period;
    var point=root.xyz+vec3f(shift.x,0.,shift.y);
    point.y-=subsidence(point.xz);
    if(point.y<1.){point.y=-100.;}
    return point;
}

fn scenery_grid(index:u32,d:f32)->vec2f{
    var cell=vec2f(f32(index%8u),f32(index/8u));
    cell-=cell%vec2f(2.)*smoothstep(140.,240.,d);
    cell.y-=cell.y%4.*smoothstep(420.,700.,d);
    return cell*vec2f(.78539816,.125);
}

fn growth(rank:f32,coverage:f32)->f32{
    return smoothstep(0.,.13,(coverage-rank)/max(.0001,1.-rank));
}

@vertex fn tree(@builtin(vertex_index) index:u32,@location(0) root:vec4f)->Leaf{
    let origin=scenery_root(root);
    if(origin.y<12.){return Leaf();}
    let delta=f.eye.xyz-origin;
    let d=length(delta)/f.scenery_scale;
    let seed=hash(root.xz*.37);
    let habitat_data=habitat_at(root.xz);
    let humid=habitat_data.r;
    let pine=seed<.22+.61*smoothstep(65.,420.,root.y)+.2*(1.-humid)+.37*(habitat_data.b-.5)+.26*f.epic;
    let cover=1.-smoothstep(480.,2450.,d);
    let size_seed=(bitcast<u32>(root.x)*1664525u)^(bitcast<u32>(root.z)*1013904223u);
    let size=f32(size_seed>>16u)/65536.;
    let scrub=1.-smoothstep(.05,.42,habitat_data.g);
    let height=(3.+15.*size)*mix(1.,.38,scrub)*growth(root.w,cover);
    let stand=smoothstep(420.,1560.,d)*smoothstep(.12,.78,habitat_data.g);
    let width=height*mix(select(.98,.58,pine),1.52,scrub)*(.79+.42*hash(root.xz*.22))*(1.+.13*f.epic+.32*stand);
    let uv=vec2f(f32(index%2u),f32((index/2u)%2u));
    let card=index/4u;
    let layer=select(0,4,pine)+(i32(hash(root.zx*.21)*4.)+i32(card))%4;
    let toward=normalize(delta+vec3f(.001,0.,.001));
    let right=normalize(vec3f(toward.z,0.,-toward.x));
    let up=vec3f(0.,1.,0.);
    let tilt=smoothstep(.45,.96,abs(toward.y));
    var along=right;
    var vertical=mix(up,cross(toward,right),tilt);
    var weight=1.;
    if(card!=0u){
        let angle=seed*1.3+f32(card)*1.5707963;
        along=vec3f(cos(angle),0.,sin(angle));
        vertical=up;
        weight=select(1.-smoothstep(420.,700.,d),1.-smoothstep(140.,240.,d),card==2u);
    }
    let wind=(.006+.001*min(22.,f.storm.y))*uv.y*sin(f.eye.w*1.7+root.x*.13+root.z*.09);
    let center=origin+height*(up*.525+vec3f(wind,0.,wind*.47));
    let lean=vec3f(seed-.5,0.,hash(root.zx*.36)-.5)*.14*f.epic;
    var p=center+(uv.x-.5)*width*along+(uv.y-.57)*height*vertical+height*uv.y*lean;
    let variation=hash(root.xz*.71+3.);
    let summer=saturate(humid*.68+habitat_data.b*.53+.23*(variation-.5));
    let deciduous=mix(vec3f(.168,.128,.046),vec3f(.056,.098,.037),summer);
    let spruce=mix(vec3f(.073,.091,.039),vec3f(.03,.061,.038),summer);
    var tint=select(deciduous,spruce,pine)*(.64+.57*variation)*(1.+.19*f.epic);
    tint=mix(tint,vec3f(.044,.072,.032)*(.8+.38*habitat_data.b),stand*.76);
    let changed=disturb_tree(p,tint,origin,seed);
    p=changed.position;
    tint=changed.tint;
    let heat=changed.heat;
    let light=direct_light(origin+up*height*.72)*(1.-.38*stand);
    return Leaf(f.vp*vec4f(p,1.),uv,p,tint,layer,vec3f(light,weight,dot(along,f.key.xyz)),heat);
}

struct LeafPixel {
    @location(0) radiance:vec4f,
    @location(1) depth:f32,
    @builtin(sample_mask) mask:u32,
}

@fragment fn foliage(v:Leaf)->LeafPixel{
    var sample:vec4f;
    if(f.epic>0.){
        let tile=vec2f(f32(v.layer%4),f32(v.layer/4));
        let uv=(v.uv+tile)*vec2f(.25,.5);
        let tree=textureSampleBias(maps,linear_repeat,uv,20,-.55).rgb;
        sample=vec4f(tree.rg,tree.b,tree.b);
    }else{
        sample=textureSampleBias(crowns,linear_repeat,v.uv,v.layer,-.33);
    }
    let alpha=smoothstep(.08,.79,sample.a)*v.lighting.y;
    let count=u32(round(4.*alpha));
    if(count==0u){discard;}
    let bark=vec3f(.066,.038,.019);
    let texel=sample.rgb/max(.001,sample.a);
    let view=v.world-f.eye.xyz;
    let dist=length(view);
    let canopy=smoothstep(490.,1420.,dist/f.scenery_scale)*texel.b;
    let albedo=mix(bark,v.tint,texel.b)*mix(texel.r,.63,.57*canopy)*1.56;
    let toward_sun=dot(view/dist,f.key.xyz);
    let through=.51*pow(saturate(toward_sun),4.)*texel.b;
    let side=(v.uv.x-.5)*1.35+(texel.g-.5)*1.55;
    let crown=mix(smoothstep(.09,.88,v.uv.y),.57,.73*canopy);
    let sunny=saturate(.08+.63*crown+side*v.lighting.z-.31*toward_sun+.37*(texel.r-.5));
    let sky=mix(vec3f(.105,.116,.077),vec3f(.42,.55,.67),crown)*skylight(v.world.y);
    let light=sky+vec3f(2.45,1.87,1.26)*sun_at(v.world.y)*v.lighting.x*(sunny+through*vec3f(1.28,1.1,.46))*(.34+.66*crown)
        +local_light(v.world,normalize(f.eye.xyz-v.world));
    var radiance=albedo*light;
    if(v.heat>.01){
        let flow=v.world.xz*.93+vec2f(v.world.y*.4-f.eye.w*1.6,v.world.y*.36);
        let flame=noise(flow)+.45*noise(flow*3.9);
        let heat=saturate(v.heat*1.26+flame-.65-v.uv.y*.96);
        radiance+=vec3f(1.8,.16,.012)*heat*heat+vec3f(1.7,.74,.05)*pow(heat,8.);
    }
    let rgb=composite(radiance,v.clip.xy/vec2f(f.right.w,f.up.w),dist);
    return LeafPixel(vec4f(rgb,0.),1./v.clip.w,(1u<<count)-1u);
}

struct Tuft {
    @builtin(position) clip:vec4f,
    @location(0) uv:vec2f,
    @location(1) color:vec3f,
    @location(2) dist:f32,
}

fn blade_ground(cell:vec2i)->f32{
    let rg=textureLoad(elevation,(cell+512)&vec2i(1023),0).rg;
    return dot(rg,vec2f(1.,256.))*(255./16.);
}

@vertex fn grass(@builtin(vertex_index) index:u32,@builtin(instance_index) instance:u32)->Tuft{
    let near=instance>=192u*192u;
    let spacing=select(.5,.15625,near);
    let cell=floor(f.eye.xz/spacing)+vec2f(f32(instance%192u),f32((instance/192u)%192u))-96.;
    let seed=hash(cell);
    let p=(cell+vec2f(seed,hash(cell.yx+23.)))*spacing;
    let delta=p-f.eye.xz;
    let limit=94.*spacing;
    if(dot(delta,delta)>limit*limit || dot(delta,f.look.xz)< -3.-limit*abs(f.look.y)){return Tuft();}
    let verge=ground_clearance(p);
    if(verge<.25+1.4*seed){return Tuft();}
    let grid=p*(1024./period);
    let tile=vec2i(floor(grid));
    let b=blade_ground(tile+vec2i(1,0));
    let c=blade_ground(tile+vec2i(0,1));
    let local=fract(grid);
    let flip=local.x+local.y>1.;
    let h=blade_ground(tile+vec2i(i32(flip)));
    let slope=select(vec2f(b,c)-h,h-vec2f(c,b),flip);
    let height=h+dot(slope,select(local,local-1.,flip))-subsidence(p);
    if(height<6. || height>610. || dot(slope,slope)>158.){return Tuft();}
    let root=vec3f(p.x,height,p.y);
    if(cut_grass(root,seed)){return Tuft();}
    let dist=distance(root,f.eye.xyz);
    let growth_factor=1.-smoothstep(.45*limit,limit,dist);
    if(growth_factor<=0.){return Tuft();}
    let habitat_data=habitat_at(p);
    let clump=noise(p*.25);
    let variant=hash(cell+4.);
    let mown=1.-smoothstep(1.,32.,verge);
    let size=(.22+.33*variant)*(.67+.71*clump)*(1.-.65*mown)*growth_factor*select(1.,.8,near);
    let corner=vec2f(f32(index%2u),f32(index/2u));
    let axis=normalize(vec2f(-delta.y,delta.x)+delta*(seed-.5)*2.5+vec2f(.0001,0.));
    let wind=sin(dot(p,vec2f(.44,.29))+f.eye.w*2.7)*min(.25,.043+.009*f.storm.y);
    let offset=axis*(corner.x-.5)*size*2.+corner.y*size*wind*vec2f(1.,.48);
    let point=root+vec3f(offset.x,(corner.y-.13)*size+dot(slope,offset)/16.-.024,offset.y);
    let crown=textureSampleLevel(canopy_height,linear_repeat,p/period+.5,0.).r;
    let shade=direct_light(root)*subject_shadow(root)*(1.-.9*crown);
    let leaf=mix(vec3f(.128,.093,.045),vec3f(.049,.079,.032),saturate(habitat_data.r+.35*clump-.36*mown));
    let light=vec3f(.29,.41,.55)*skylight(height)+vec3f(1.51,1.28,.93)*shade*sun_at(height)*saturate(dot(f.key.xyz,normalize(vec3f(-slope.x,16.,-slope.y)))+.14);
    let tint=leaf*light*(.42+1.1*corner.y)*(.62+.65*seed);
    let uv=(corner+floor(vec2f(4.*variant%2.,2.*variant)))*.5;
    return Tuft(f.vp*vec4f(point,1.),uv,tint,dist);
}

@fragment fn blades(v:Tuft)->LeafPixel{
    let blade=textureSampleBias(maps,linear_repeat,v.uv,21,-.35).rgb;
    let count=u32(round(4.*smoothstep(.09,.78,blade.b)));
    if(count==0u){discard;}
    let color=v.color*blade.r*1.95/max(.01,blade.b);
    let rgb=composite(color,v.clip.xy/vec2f(f.right.w,f.up.w),v.dist);
    return LeafPixel(vec4f(rgb,0.),1./v.clip.w,(1u<<count)-1u);
}
