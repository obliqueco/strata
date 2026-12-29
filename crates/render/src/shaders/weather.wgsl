@group(0) @binding(7) var noise_out: texture_storage_3d<rgba8unorm,write>;
@group(0) @binding(8) var shapes: texture_3d<f32>;
@group(0) @binding(9) var light_out: texture_storage_3d<rgba8unorm,write>;
@group(0) @binding(10) var sunlight: texture_3d<f32>;
@group(0) @binding(11) var air_out: texture_storage_3d<rgba16float,write>;
@group(0) @binding(12) var air: texture_3d<f32>;
@group(0) @binding(27) var air_history: texture_3d<f32>;
@group(0) @binding(39) var<storage,read> drop_phase: array<vec4f>;
@group(0) @binding(40) var rain_map: texture_2d<f32>;
@group(0) @binding(44) var<storage,read_write> cloud_strips:array<vec2u>;
@group(0) @binding(47) var cloud_detail:texture_3d<f32>;

const period = 16384.;
const weather_span = 5.*period;
const noise_span = .5*weather_span;
const base = 670.;
const thickness = 2010.;
const column_height = 7040.;
const cloud_extinction = .017;
const far_air = 18000.;

fn lattice(q:vec3i, frequency:i32)->vec3f {
    let p=vec3u((q+frequency)%frequency);
    var v=p*vec3u(1597334677,3812015801,2798796415);
    v=(v.x^v.y^v.z)*vec3u(2246822519,3266489917,668265263);
    v=(v^(v>>vec3u(16)))*vec3u(2246822519);
    return vec3f(v^(v>>vec3u(13)))*(1./4294967296.);
}

fn value3(p:vec3f, frequency:i32)->f32 {
    let w=p*f32(frequency);
    let i=vec3i(floor(w));
    let a=smoothstep(vec3f(0),vec3f(1),fract(w));
    let l=vec4f(lattice(i,frequency).x,lattice(i+vec3i(0,1,0),frequency).x,
                lattice(i+vec3i(0,0,1),frequency).x,lattice(i+vec3i(0,1,1),frequency).x);
    let r=vec4f(lattice(i+vec3i(1,0,0),frequency).x,lattice(i+vec3i(1,1,0),frequency).x,
                lattice(i+vec3i(1,0,1),frequency).x,lattice(i+vec3i(1),frequency).x);
    let m=mix(l,r,a.x);
    let n=mix(m.xz,m.yw,a.y);
    return mix(n.x,n.y,a.z);
}

fn cells(p:vec3f, frequency:i32)->f32 {
    let w=p*f32(frequency);
    let i=vec3i(floor(w));
    var nearest=1.;
    for(var z=-1;z<=1;z++){
        for(var y=-1;y<=1;y++){
            for(var x=-1;x<=1;x++){
                let o=vec3i(x,y,z);
                let delta=vec3f(o)+.1+.8*lattice(i+o,frequency)-fract(w);
                nearest=min(nearest,dot(delta,delta));
            }
        }
    }
    return 1.-sqrt(nearest);
}

@compute @workgroup_size(4,4,4)
fn weather_noise(@builtin(global_invocation_id) id:vec3u) {
    let p=(vec3f(id)+.5)/vec3f(textureDimensions(noise_out));
    let broad=value3(p,4);
    let medium=value3(p,8);
    let fine=.55*value3(p,16)+.3*value3(p,32)+.15*value3(p,64);
    let billow=.68*cells(p,8)+.32*cells(p,16);
    textureStore(noise_out,id,vec4f(.53*broad+.27*medium+.2*fine,billow,fine,broad));
}

fn moving(p:vec3f)->vec3f {
    return p-vec3f(f.drift.x,0.,f.drift.y);
}

fn cloud_coords(p:vec3f)->vec3f {
    return p/noise_span+vec3f(f.bolt.w,0.,f.fallen.w);
}

fn rain_cover(p:vec2f)->vec2f {
    return textureSampleLevel(rain_map,linear_repeat,p/weather_span,0.).rg;
}

fn rain_field(p:vec2f)->f32 {
    let rain=smoothstep(vec2f(.3),vec2f(.76),rain_cover(p));
    return mix(rain.x,rain.y,f.advection.w);
}

fn overturn(eddy:vec2f)->vec3f {
    let across=dot(eddy,f.flow.zw);
    let lift=dot(eddy,vec2f(-f.flow.w,f.flow.z));
    return vec3f(-f.flow.y*across,lift,f.flow.x*across);
}

fn cloud_join(a:f32,b:f32,r:f32)->f32 {
    let k=max(0.,r-abs(a-b));
    return max(a,b)+.25*k*k/r;
}

fn low_cloud(p:vec3f,h:f32)->vec2f {
    let uvw=cloud_coords(p)+vec3f(.36,.53,.71);
    let front=textureSampleLevel(shapes,linear_repeat,vec3f(uvw.x,.37,uvw.z),0.);
    let cover=rain_cover(p.xz);
    let showers=smoothstep(0.,.5,f.front.y*(1.-f.advection.w));
    let banks=smoothstep(vec2f(.06),vec2f(.42),cover);
    let breaks=showers*(1.-banks.x);
    let bank=max(banks.x*showers,banks.y*f.front.x);
    let humidity=.52*(cover.x-.5)+.48*(front.a-.5);
    let sheet=smoothstep(.29,.84,f.sky.x+.55*humidity)*(1.-breaks);
    let wind=uvw-vec3f(f.front.z,0.,f.front.w)*(h*29./noise_span);
    let across=4.*wind.x-wind.z;
    let along=wind.x+2.*wind.z;
    let street=vec3f(across,.42,along)+(front.rbg-.5)*.15;
    let lane=textureSampleLevel(shapes,linear_repeat,street,0.);
    let eddy=overturn(lane.gb-.5);
    let q=wind+.014*eddy+.019*(lane.gbr-.5);
    let roll=textureSampleLevel(shapes,linear_repeat,vec3f(2.*across,q.y*4.,along)+.11*(lane.gbr-.5),0.);
    let form=textureSampleLevel(shapes,linear_repeat,q*vec3f(7.,5.,9.)+.04*roll.brg,0.);
    let moisture=.46*(lane.r-.5)+.22*(front.r-.5)+.23*(roll.r-.5)+.135*humidity;
    let fuel=moisture-.066+.185*f.sky.x-.045*f.front.x;
    let swell=fuel+.11*(roll.g-.46)+.154*(form.r-.5)+.065*eddy.y;
    let floor_y=base+264.-184.*bank+220.*(front.g-.5)+172.*(lane.b-.5)+175.*(form.g-.5);
    let rise=p.y-floor_y;
    let top=470.+765.*bank+610.*(lane.r-.5)+410.*(form.g-.5)+310.*(front.g-.5);
    let layer=min(top-rise,1450.*(sheet-.45)+1330.*(lane.r-.5)+470.*(roll.g-.5));
    let breadth=3600.*swell+135.*(form.g-.45);
    let shelf=min(breadth,300.+1450.*swell+180.*(roll.g-.5)-rise);
    let lift=smoothstep(-.012,.205,swell+.16*(lane.g-.44)+.08*eddy.y);
    let height=225.+lift*(1020.+610.*(lane.a-.5)+570.*(form.g-.46));
    let crown=length(vec2f(max(0.,425.-breadth),max(0.,rise-height+425.)));
    let towers=425.-crown+135.*(form.r-.5);
    let heaps=cloud_join(shelf,towers,125.);
    let deck=max(layer,top-rise-1750.*(1.-bank));
    let body=cloud_join(heaps,deck,145.);
    let edge=min(min(rise,base+thickness-p.y),body)-740.*breaks;
    let wet=mix(.14,.81,smoothstep(-.03,.125,swell));
    let water=mix(wet,.48,max(sheet,bank))*smoothstep(-35.,155.,rise);
    return vec2f(edge,water*(1.-breaks));
}

fn turret(q:vec2f,h:f32,width:f32,top:f32)->f32 {
    let cap=max(0.,(h-top)*1.85+width);
    return width-length(vec3f(q,cap));
}

fn cumulonimbus(p:vec3f)->vec2f {
    var nearest=9.;
    var local=vec2f(0.);
    var cell=f.cells[0];
    for(var i=0;i<3;i++){
        let bounds=f.cells[i].bounds;
        let delta=p.xz-bounds.xy;
        let q=(delta-round(delta/weather_span)*weather_span)/bounds.z;
        let r=dot(q,q);
        if(r<nearest){
            nearest=r;
            local=q;
            cell=f.cells[i];
        }
    }
    let h=(p.y-base)/(cell.bounds.w-base);
    let floor_rise=.07*nearest;
    if(nearest>=9. || h>1.18 || h<floor_rise-.05){return vec2f(-600.,0.);}
    let growth=smoothstep(.62*h,.29+.65*h,f.front.x);
    if(growth==0.){return vec2f(-600.,0.);}
    let axis=cell.profile.xy;
    let maturity=cell.profile.w*smoothstep(.36,.97,f.front.x);
    let aspect=cell.profile.z;
    let along=vec2f(dot(local,axis),dot(local,vec2f(-axis.y,axis.x)));
    let downwind=f.flow.xy-.21*vec2f(-f.flow.y,f.flow.x);
    let cross=vec2f(-axis.y,axis.x);
    let shear=vec2f(dot(downwind,axis),dot(downwind,cross));
    let uv=cloud_coords(p)-vec3f(downwind.x,0.,downwind.y)*(.024*h);
    let tower=textureSampleLevel(shapes,linear_repeat,uv*vec3f(4.,3.,4.)+.27,0.);
    let lean=h*shear*(.12+.28*maturity);
    let q=(along-lean+.34*(tower.rb-.5))/vec2f(1.,aspect);
    let foot=1.-smoothstep(.08,.49,h);
    let spread=.55+.46*(1.-aspect);
    let rise=smoothstep(.02,.86,f.front.x);
    let trailing=smoothstep(.19,.95,f.front.x);
    let main=turret(q+vec2f(.11,.02),h,.46+.24*foot,1.07*rise);
    let flank=turret(q-vec2f(spread,.14),h,.31+.21*foot,(.84-.38*maturity)*trailing);
    let rear=turret(q+vec2f(spread,-.21),h,.33+.21*foot,(.69+.19*axis.y)*rise);
    let bud=turret(q+vec2f(.32,.49),h,.31+.11*foot,(.59+.21*axis.x)*trailing);
    let towers=cloud_join(max(main,bud),max(flank,rear),.08);
    let blown=along-lean+.2*(tower.rb-.5)-shear*(.71*maturity);
    let fan=vec2f(dot(blown,shear),dot(blown,vec2f(-shear.y,shear.x)));
    let anvil=length(fan/vec2f(.77+1.05*maturity,.56+.47*maturity));
    let lid=.96+.06*(tower.r-.5)-.05*anvil;
    let ice=min(.56*(1.-anvil),min(lid-h,h-lid+.28-.22*anvil)*4.);
    let cap=ice-1.12*(1.-maturity)*(1.-maturity);
    let shape=cloud_join(towers,cap,.07);
    if(shape<-.54){return vec2f(-600.,0.);}
    let plume=uv+.012*overturn(tower.gb-.5)*smoothstep(.05,.63,h);
    let lobes=textureSampleLevel(shapes,linear_repeat,plume*vec3f(8.,7.,8.)+.036*tower.gbr,0.);
    let frozen=maturity*smoothstep(.68,.93,h)*smoothstep(-.1,.25,cap-towers);
    let lift=vec3f(0.,f.advection.z,0.);
    let roll=textureSampleLevel(shapes,linear_repeat,plume*vec3f(14.,12.,14.)-lift,0.);
    let heads=.42*(tower.g-.43)+.32*(lobes.g-.43)+.22*(lobes.r-.5)+.19*(roll.g-.46);
    let floor_h=.034+.07*(lobes.r-.5)+.043*(roll.g-.4)+floor_rise;
    let outline=shape+heads*(1.-.77*frozen);
    let depth=min(outline*cell.bounds.z*.67,(h-floor_h)*(cell.bounds.w-base));
    let wet=mix(1.,.21,frozen)*growth*f.front.x;
    return vec2f(depth,wet);
}

fn cloud_body(p:vec3f)->vec2f {
    let h=(p.y-base)/thickness;
    var body=vec2f(-600.,0.);
    if(h<1.){body=low_cloud(p,h);}
    if(f.front.x>0. && p.y<min(7450.,base+10000.*f.front.x)){
        let tower=cumulonimbus(p);
        let blend=smoothstep(-80.,80.,tower.x-body.x);
        body=vec2f(cloud_join(body.x,tower.x,80.),mix(body.y,max(tower.y,core_density(body)),blend));
    }
    let drift=vec3f(f.shear.x,0.,f.shear.y)/noise_span;
    if(p.y>2480. && p.y<4150.){
        let uv=cloud_coords(p)-drift;
        let layer=textureSampleLevel(shapes,linear_repeat,uv*vec3f(3.,9.,3.),0.);
        let tufts=textureSampleLevel(shapes,linear_repeat,uv*vec3f(15.,21.,11.)+layer.rbg*.042,0.);
        let sheet=smoothstep(.31,.86,f.sky.x+.56*(layer.a-.5));
        let slab=215.+105.*sheet-abs(p.y-3300.+270.*(layer.g-.5));
        let cover=layer.r+mix(.4,.14,sheet)*(tufts.g-.5)+.16*sheet-.1*f.front.x;
        let edge=min(slab,1500.*(cover-.69));
        if(edge>body.x){body=vec2f(edge,.095+.125*sheet);}
    }
    if(p.y>5980.){
        let uv=cloud_coords(p)-2.*drift;
        let high=textureSampleLevel(shapes,linear_repeat,uv*vec3f(2.,4.,3.)+.43,0.);
        let strands=vec3f(uv.x+2.*uv.z,16.*uv.y,12.*uv.x-5.*uv.z+6.*uv.y);
        let wisp=textureSampleLevel(shapes,linear_repeat,strands+.14*high.agr,0.);
        let slab=420.-abs(p.y-6950.+340.*(high.g-.5));
        let veil=smoothstep(.16,.66,f.sky.x+.55*(high.a-.5));
        let streak=high.r+.85*(wisp.r-.5)-.11*f.front.x;
        let edge=min(slab,1450.*(streak-.53+.24*veil));
        if(edge>body.x && body.x< -120.){body=vec2f(edge,.014+.013*veil);}
    }
    return body;
}

fn core_density(body:vec2f)->f32 {
    return body.y*smoothstep(-65.,mix(215.,105.,body.y),body.x);
}

fn cached_body(p:vec3f)->vec2f {
    let packed=textureSampleLevel(sunlight,linear_repeat,vec3f(p.xz/weather_span,layer_uv(p.y)),0.).ba;
    return vec2f((packed.x-.5)*1200.,packed.y*packed.y);
}

fn layer_height(u:f32)->f32 {
    return column_height*u*(.32+.68*u);
}

fn layer_uv(y:f32)->f32 {
    let inset=.5/f32(textureDimensions(sunlight).z);
    let h=saturate((y-base)/column_height);
    return clamp((sqrt(.1024+2.72*h)-.32)/1.36,inset,1.-inset);
}

fn ridge_flow(p:vec3f,h:f32)->vec3f {
    if(h>=1.){return p;}
    let upwind=p.xz+f.drift-160.*f.flow.xy;
    let ridge=textureSampleLevel(elevation,linear_repeat,upwind/period+.50048828125,0.);
    let height=dot(ridge.rg,vec2f(1.,256.))*(255./16.);
    if(height<200.){return p;}
    let clearance=p.y-height+subsidence(upwind);
    let influence=smoothstep(200.,760.,height)*(1.-smoothstep(100.,970.,clearance));
    let downhill=clamp((ridge.ba*255.-128.)/64.,vec2f(-.8),vec2f(.8));
    let slope=dot(downhill,f.flow.xy);
    let bypass=(downhill-slope*f.flow.xy)*68.;
    let rise=83.-58.*slope;
    return p-influence*(1.-smoothstep(.78,1.,h))*vec3f(bypass.x,rise,bypass.y);
}

fn cloud_water(p:vec3f,body:vec2f,foot:f32)->f32 {
    if(body.x< -300. || body.y<.0002){return 0.;}
    let height=saturate((p.y-base-100.)/590.);
    let soft=max(1.-smoothstep(.08,.73,body.y),.55*(1.-height));
    let rise=vec3f(0.,f.advection.z,0.);
    let drift=vec3f(f.shear.x,0.,f.shear.y)/noise_span;
    var q=cloud_coords(p);
    if(p.y>5900. && body.y<.08){
        let uv=q-2.*drift;
        let strand=vec3f(uv.x+2.*uv.z,uv.y,2.*uv.x-uv.z);
        let broad=textureSampleLevel(cloud_detail,linear_repeat,strand*vec3f(3.,22.,11.),0.).a;
        let slim=textureSampleLevel(cloud_detail,linear_repeat,strand*vec3f(7.,44.,32.)+.54*(broad-.5),0.).a;
        let streak=mix(broad,slim,.65*smoothstep(.28,.65,broad));
        return body.y*smoothstep(-90.,235.,body.x+570.*(streak-.5))*1.65*smoothstep(.23,.81,streak);
    }
    if(p.y>2600. && p.y<4200. && body.y<.3){q-=drift;}
    let big=textureSampleLevel(cloud_detail,linear_repeat,q*46.-rise,log2(max(1.,foot*.144)));
    let wide=textureSampleLevel(cloud_detail,linear_repeat,q*15.,log2(max(1.,foot*.047)));
    let strength=mix(.72,1.3,big.a)*(.08+.92*height)*mix(.53,1.12,smoothstep(.1,.8,body.y));
    let heads=(wide.r-.56)*mix(265.,540.,body.y);
    let grown=((big.r-.56)*163.+heads)*strength;
    let held=min(grown,0.)+max(grown,0.)*smoothstep(-270.,-12.,body.x);
    let torn=(big.b-.55)*259.+(wide.b-.55)*201.;
    var inside=body.x+mix(held,torn,soft);
    var grain=(.62+.76*big.a)*mix(1.,.45+wide.b,soft);
    if(foot<19. && inside> -80. && inside<220.){
        let rotated=vec3f(192.*q.x-144.*q.z,240.*q.y,144.*q.x+192.*q.z);
        let fine=textureSampleLevel(cloud_detail,linear_repeat,rotated-5.*rise,log2(max(1.,foot*.75)));
        let fade=1.-smoothstep(8.,19.,foot);
        inside+=mix((fine.g-.56)*52.*strength,(fine.b-.55)*86.,soft)*fade;
        grain*=mix(1.,.45+fine.g,fade);
    }
    let edge=max(mix(23.,185.,soft),foot*.85);
    let rim=smoothstep(0.,edge,inside);
    let core=mix(mix(.86,.45,soft),1.,saturate(inside/170.));
    return min(1.,body.y*rim*core*grain);
}

fn cloud_footprint(dist:f32)->f32 {
    return max(1.,dist*2.*length(f.up.xyz)/f.cloud_size.y);
}

fn cloud_lod(p:vec3f,h:f32,dist:f32)->f32 {
    var parcel=p;
    if(dist<5600.){
        parcel=mix(ridge_flow(p,h),p,smoothstep(4000.,5600.,dist));
    }
    return cloud_water(parcel,cached_body(parcel),cloud_footprint(dist));
}

fn strip_index(id:vec3u,size:vec3u)->u32 {
    let height=arrayLength(&cloud_strips)/(size.x*size.z);
    return (id.z*height+id.y%height)*size.x+id.x;
}

@compute @workgroup_size(8,8)
fn snapshot_clouds(@builtin(global_invocation_id) invocation:vec3u) {
    let id=invocation+vec3u(0u,8u*u32(f.sky.w),0u);
    let index=strip_index(id,textureDimensions(sunlight));
    cloud_strips[index].x=pack4x8unorm(textureLoad(sunlight,id,0));
}

@compute @workgroup_size(8,8)
fn blend_clouds(@builtin(global_invocation_id) invocation:vec3u,@builtin(num_workgroups) groups:vec3u) {
    let age=invocation.y/8u;
    if((u32(f.shear.w)&(1u<<age))==0u){return;}
    let size=textureDimensions(light_out);
    let y=(size.y+u32(f.shear.z)*8u-age*8u+invocation.y%8u)%size.y;
    let id=vec3u(invocation.x,y,invocation.z);
    let pair=cloud_strips[strip_index(id,size)];
    let t=f32(age+1u)/f32(groups.y);
    textureStore(light_out,id,mix(unpack4x8unorm(pair.x),unpack4x8unorm(pair.y),t));
}

@compute @workgroup_size(8,8)
fn sunlight_volume(@builtin(global_invocation_id) invocation:vec3u,@builtin(num_workgroups) groups:vec3u) {
    let id=invocation+vec3u(0u,8u*u32(f.sky.w),0u);
    let size=textureDimensions(light_out);
    let ground=(vec2f(id.xy)+.5)*weather_span/vec2f(size.xy);
    var depth=0.;
    for(var i=i32(size.z)-1;i>=0;i--){
        var delta=0.;
        let low=layer_height(f32(i)/f32(size.z));
        let high=layer_height(f32(i+1)/f32(size.z));
        let samples=max(select(2,1,low>thickness),i32(ceil((high-low)/(330.*f.key.y))));
        let dz=(high-low)/f32(samples);
        for(var j=0;j<samples;j++){
            let y=base+low+(f32(j)+.5)*dz;
            let p=vec3f(ground.x,0.,ground.y)+f.key.xyz*(y/f.key.y);
            delta+=core_density(cloud_body(p))*cloud_extinction*dz/f.key.y;
        }
        let t=depth+.5*delta;
        let h=(f32(i)+.5)/f32(size.z);
        let point=vec3f(ground.x,base+layer_height(h),ground.y);
        let body=cloud_body(point);
        let value=vec4f(exp(-t),exp(-.18*t),.5+body.x/1200.,sqrt(body.y));
        let voxel=vec3u(id.xy,u32(i));
        if(groups.y==1u){
            cloud_strips[strip_index(voxel,size)].y=pack4x8unorm(value);
        }else{
            textureStore(light_out,voxel,value);
        }
        depth+=delta;
    }
}

fn illumination(p:vec3f)->vec2f {
    let uv=(p.xz-f.key.xz*(p.y/f.key.y))/weather_span;
    return textureSampleLevel(sunlight,linear_repeat,vec3f(uv,layer_uv(p.y)),0.).rg;
}

fn terrain_light(p:vec3f)->f32 {
    if(p.y>=2040.){return 1.;}
    let fade=tile_fade(p.xz);
    if(fade>=1.){return 1.;}
    let height=textureSampleLevel(relief,linear_repeat,p.xz/period+.50048828125,0.).g*2040.;
    if(p.y>=height){return 1.;}
    let shadow=height-subsidence(p.xz);
    return mix(smoothstep(-24.,0.,p.y-shadow),1.,fade);
}

fn direct_light(p:vec3f)->f32 {
    let visibility=illumination(moving(p));
    // No direct sun, and so no glint, gets through full overcast.
    return .045*(1.-gloom(p.y))+(1.-.045)*dot(visibility,vec2f(.72,.28))*terrain_light(p);
}

fn phase(mu:f32,g:f32)->f32 {
    let denom=1.+g*g-2.*g*mu;
    return (1.-g*g)/(denom*sqrt(denom));
}

fn rainbow(d:vec3f)->vec3f {
    if(f.front.y<=0. || f.solar.y<=0.){return vec3f(0.);}
    let radius=acos(clamp(dot(d,-f.solar.xyz),-1.,1.));
    let bins=arrayLength(&drop_phase);
    let x=clamp(radius*(f32(bins)/3.14159265)-.5,0.,f32(bins-1u));
    let i=min(u32(x),bins-2u);
    let spectrum=mix(drop_phase[i].rgb,drop_phase[i+1u].rgb,x-f32(i));
    return .5*f.light.rgb*smoothstep(0.,.035,f.solar.y)*spectrum;
}

fn sea_fog(p:vec3f)->f32 {
    let height=max(p.y,0.);
    let haze=.000015*exp(-height/110.);
    if(height>212.){return haze;}
    let banks=textureSampleLevel(shapes,linear_repeat,p*vec3f(2.,7.,2.)/period+.32,0.);
    let streak=textureSampleLevel(shapes,linear_repeat,p*vec3f(6.,15.,6.)/period,0.);
    let coverage=smoothstep(.49,.74,banks.r+.46*(streak.r-.5));
    let layer=height-48.-60.*(banks.g-.5);
    let ribbon=exp(-layer*layer/1800.);
    return haze+.00049*coverage*ribbon;
}

fn droplets(mu:f32)->f32 {
    return .0795775*(.5*phase(mu,.97)+.47*phase(mu,.8)+.03*phase(mu,-.4));
}

fn scatter_cloud(h:f32,light:vec2f,ground:f32,mu:f32,open:f32,slope:f32,coarse:f32)->vec3f {
    let height=saturate(h*.43);
    let dull=max(f.sky.x*f.sky.x,f.front.x)*(1.-smoothstep(.08,.91,h));
    let above=mix(vec3f(.24,.33,.485),vec3f(.32,.42,.57),height);
    let below=vec3f(.095,.127,.18)*(.72+.28*coarse);
    let ambient=mix(below,above,open)*f.ambient.rgb;
    let front=max(-log(max(.000001,light.x)),-log(max(.001,light.y))/.18);
    let deep=-log(max(.001,coarse))/.18;
    let once=droplets(mu)*light.x;
    let some=.0795775*.93*phase(mu,.55)*exp(-.148*front);
    let few=.0795775*.204*phase(mu,.2)*exp(-.1235*front);
    let deeper=max(front-deep,0.);
    let way=front-deeper+16.*(1.-exp(-deeper/16.));
    let close=.412+.38*(1.42+.0525*deep)/(1.+.125*way);
    let lump=1.+.58*(slope-.5)/(1.+.1*front);
    let facing=(.11+.38*open+.59*slope)*(.055+.945*light.y);
    let bounce=facing*close*lump;
    let direct=sun_at(base+h*thickness);
    let sun=direct*((once+some+few)*ground+vec3f(1.,.969,.925)*bounce);
    return (ambient+sun)*(1.-.32*dull);
}

fn cloud_light(p:vec3f,h:f32,light:vec2f,ground:f32,mu:f32,mass:f32,dist:f32)->vec3f {
    let weight=smoothstep(.002,.046,mass)*(1.-smoothstep(6800.,11400.,dist*(1.-.46*f.epic)));
    var open=.29+.61*light.y;
    var slope=light.x;
    var visibility=light;
    if(weight>0.){
        let skyward=cached_body(p+vec3f(0.,265.,0.));
        let ceiling=cached_body(p+vec3f(0.,760.,0.));
        let shadow=skyward.y*smoothstep(-275.,410.,skyward.x);
        let deep=ceiling.y*smoothstep(-385.,510.,ceiling.x);
        let first=p+f.key.xyz*43.;
        let next=p+f.key.xyz*151.;
        let foot=cloud_footprint(dist);
        let near_body=cached_body(first);
        let far_body=cached_body(next);
        let resolved=1.-smoothstep(3200.,6000.,dist);
        var head=core_density(near_body);
        var flank=core_density(far_body);
        if(resolved>0.){
            head=mix(head,cloud_water(first,near_body,max(foot,5.)),resolved);
            if(f.epic>0.){
                flank=mix(flank,cloud_water(next,far_body,max(foot,15.)),resolved);
            }
        }
        let path=(86.*head+154.*flank)*cloud_extinction;
        let away=p+f.key.xyz*240.;
        var rest=illumination(away);
        if(f.key.y<.3){
            let dy=vec3f(0.,37.+h*24.,0.);
            let neighbours=.5*(illumination(away+dy)+illumination(away-dy));
            rest=mix(rest,neighbours,.58*(1.-smoothstep(.12,.3,f.key.y)));
        }
        visibility=mix(light,rest*exp(-path*vec2f(1.,.18)),weight);
        slope=mix(slope,saturate(.46+.84*mass-1.03*head-.37*flank),weight);
        let high=.86*exp(-1.18*shadow-.64*deep-.62*head-.32*flank);
        open=mix(open,.13+.87*high,weight);
    }
    return scatter_cloud(h,visibility,ground,mu,open,slope,light.y);
}

fn distant_clouds(eye:vec3f,d:vec3f,mu:f32,jitter:f32)->vec4f {
    let above=smoothstep(3300.,9700.,eye.y);
    let reach=mix(34500.,78000.,above);
    let slope=select(d.y,.00001,abs(d.y)<.00001);
    let ends=(vec2f(base-490.,base+column_height)-eye.y)/slope;
    let start=max(far_air,min(ends.x,ends.y));
    let stop=min(reach,max(ends.x,ends.y));
    var result=vec4f(0,0,0,1);
    if(stop<=start){return result;}
    let count=clamp(ceil((stop-start)/mix(520.,260.,above)),4.,80.);
    let step=(stop-start)/count;
    let haze=mix(vec3f(.23,.4,.63)*f.ambient.rgb,min(sky(d),vec3f(1.5)),.64);
    for(var i=0.;i<count;i+=1.){
        if(result.a<.009){break;}
        let t=start+(i+.29+.42*fract(jitter+.618034*i))*step;
        let delta=t-far_air;
        var shift=vec2f(0.);
        if(t>33000.){
            let warp=textureSampleLevel(shapes,linear_repeat,vec3f(d.xz*t*.000009,.63),0.).ra-.5;
            shift=(warp-vec2f(-d.z,d.x)*.28)*min((t-33000.)*.68,19700.)*(1.-.65*f.front.x);
        }
        let p=eye+t*d+vec3f(shift.x,(t*t-far_air*far_air)/12742000.,shift.y);
        let h=(p.y-base)/thickness;
        if(h<0. || p.y>base+column_height){continue;}
        let body=cached_body(p);
        if(body.x< -300.){continue;}
        var mass=core_density(body);
        if(t<35000.){
            mass=mix(cloud_water(p,body,cloud_footprint(t)),mass,smoothstep(far_air,35000.,t));
        }
        if(mass<.00025){continue;}
        mass*=pow(1.-smoothstep(.58*reach,reach,t),3.);
        let light=illumination(p);
        let lit=scatter_cloud(h,light,1.,mu,.29+.61*light.y,light.x,light.y);
        let source=mix(haze,lit,exp(-delta*mix(.00016,.000022,above)));
        let trans=exp(-cloud_extinction*step*mass);
        result=vec4f(result.rgb+result.a*(1.-trans)*source,result.a*trans);
    }
    return result;
}

fn cloud_ray(id:vec2u)->vec3f {
    let clip=(vec2f(id)+.5)/f.cloud_size*vec2f(2.,-2.)+vec2f(-1.,1.)-f.temporal.yz;
    return normalize(f.look.xyz+clip.x*f.right.xyz+clip.y*f.up.xyz);
}

fn cloud_sample(block:vec2u)->vec2u {
    let size=vec2u(u32(f.cloud_stride),2u);
    let phase=(block.x*1597334677u)^(block.y*3812015801u);
    let offset=vec2u(phase>>16u,phase>>25u);
    return block*size+((vec2u(f.sweep)+offset)%size);
}

// Each frame marches one ray per block and reprojects the rest.
@compute @workgroup_size(8,8)
fn integrate_sky(@builtin(global_invocation_id) id:vec3u) {
    let cell=cloud_sample(id.xy);
    if(all(cell<vec2u(f.cloud_size))){march_sky(cell);}
}

fn previous_sky(at:vec2f,area:vec2f,size:vec3f)->vec4f {
    let center=floor(at-.5)+.5;
    let t=at-center;
    let a=-.5*t*(1.-t)*(1.-t);
    let d=-.5*t*t*(1.-t);
    let mid=1.-a-d;
    let c=t*(.5+t*(2.-1.5*t));
    let uv=(center+c/mid)/size.xy;
    let lo=max(vec2f(.5),center-1.)/size.xy;
    let hi=min(area-.5,center+2.)/size.xy;
    let z=1.-.5/size.z;
    let base_color=textureSampleLevel(air_history,linear_repeat,vec3f(uv,z),0.);
    let x=a.x*textureSampleLevel(air_history,linear_repeat,vec3f(lo.x,uv.y,z),0.)
         +d.x*textureSampleLevel(air_history,linear_repeat,vec3f(hi.x,uv.y,z),0.);
    let y=a.y*textureSampleLevel(air_history,linear_repeat,vec3f(uv.x,lo.y,z),0.)
         +d.y*textureSampleLevel(air_history,linear_repeat,vec3f(uv.x,hi.y,z),0.);
    let detail=base_color*(mid.x+mid.y-2.)+x+y;
    let result=max(vec4f(0.),base_color+clamp(detail,vec4f(-.032),vec4f(.032)));
    return vec4f(result.rgb,min(1.,result.a));
}

@compute @workgroup_size(8,8)
fn reproject_sky(@builtin(global_invocation_id) id:vec3u) {
    let block=id.xy/vec2u(u32(f.cloud_stride),2u);
    if(any(id.xy>=vec2u(f.cloud_size)) || all(id.xy==cloud_sample(block))){return;}
    let size=vec3f(textureDimensions(air_out));
    let d=cloud_ray(id.xy);
    let origin=f.previous_world*vec4f(-f.advection.x,0.,-f.advection.y,1.);
    let along=f.previous_world*vec4f(d,0.);
    let near=origin+along*max(260.,base-f.eye.y);
    let far=origin+along*far_air;
    let bounds=max(abs(near.xy)/max(.001,near.w),abs(far.xy)/max(.001,far.w));
    if(f.temporal.x==0. || min(near.w,far.w)<=0. || max(bounds.x,bounds.y)>1.){
        march_sky(id.xy);
        return;
    }
    textureStore(air_out,vec3u(id.xy,0u),vec4f(0,0,0,1));
    let old_size=f.previous_cloud_width*vec2f(1.,.5625);
    var transmittance=1.;
    var weight=0.;
    var parallax=0.;
    var previous=0.;
    for(var i=1u;i<u32(size.z);i++){
        let u=f32(i)/(size.z-1.);
        let distance=far_air*u*u;
        let inverse_depth=(parallax+.006/distance)/(weight+.006);
        let point=along+origin*inverse_depth;
        let uv=.5+vec2f(.5,-.5)*point.xy/point.w;
        let at=clamp(uv*old_size,vec2f(.5),old_size-.5);
        if(i==u32(size.z)-1u){
            textureStore(air_out,vec3u(id.xy,i),previous_sky(at,old_size,size));
            break;
        }
        let old=textureSampleLevel(air_history,linear_repeat,vec3f(at/size.xy,(f32(i)+.5)/size.z),0.);
        let spacing=distance-previous;
        let height=f.eye.y+d.y*(distance-.5*spacing);
        let opacity=max(0.,transmittance-old.a-.00005*spacing)*smoothstep(base-120.,base+80.,height);
        weight+=opacity;
        parallax+=opacity/max(80.,distance-.5*spacing);
        transmittance=old.a;
        previous=distance;
        textureStore(air_out,vec3u(id.xy,i),old);
    }
}

fn march_sky(id:vec2u) {
    let size=textureDimensions(air_out);
    let d=cloud_ray(id);
    let eye=moving(f.eye.xyz);
    let mu=dot(d,f.key.xyz);
    let forward=.80*phase(mu,.62)+.2*phase(mu,-.22);
    let haze_light=mix(vec3f(.148,.285,.54)*f.ambient.rgb,min(sky(d),vec3f(1.3)),.32);
    let beam=warm*sun_at(max(eye.y,0.))*(.058+.052*phase(mu,.63));
    let bow=rainbow(d);
    let jitter=fract(52.982*fract(dot(vec2f(id),vec2f(.06711056,.00583715))));
    var result=vec4f(0,0,0,1);
    var opacity=0.;
    var parallax=0.;
    var near=0.;
    let end=select(far_air,min(far_air,(eye.y+40.)/-min(-.00001,d.y)),d.y<0.);
    let detail=mix(1.24,1.,f.epic);
    let resolution=2.*length(f.up.xyz)/f.cloud_size.y;
    textureStore(air_out,vec3u(id,0u),result);
    for(var i=1u;i<size.z;i++){
        if(near>=end || result.a<.007){
            for(var rest=i;rest<size.z;rest++){
                textureStore(air_out,vec3u(id,rest),result);
            }
            return;
        }
        let u=f32(i)/f32(size.z-1u);
        let far=far_air*u*u;
        let clear=eye.y+min(near*d.y,far*d.y)>base+column_height;
        let below=eye.y+max(near*d.y,far*d.y)<base;
        let high=eye.y+min(near*d.y,far*d.y)>base+thickness;
        let cloud_step=max(29.+.006*near,near*resolution*2.1);
        let fog_step=select(72.+.01*near,112.+.016*near,below && f.front.y<=0.);
        let spacing=select(cloud_step,fog_step,below||high)*detail;
        let stride=mix(12.,spacing,smoothstep(0.,470.,near));
        let count=select(clamp(ceil((far-near)/select(stride,spacing,below)),1.,24.),1.,clear);
        let step=(far-near)/count;
        for(var j=0.;j<count;j+=1.){
            if(result.a<.007){break;}
            let t=near+(j+.29+.42*fract(jitter+.618034*j))*step;
            let p=eye+t*d;
            if(p.y < -40.){break;}
            let h=(p.y-base)/thickness;
            var mass=0.;
            if(h>0. && p.y<base+column_height){
                mass=max(0.,cloud_lod(p,h,t)-.0002);
            }
            var fog=0.;
            if(p.y<850.){fog=sea_fog(p)*(1.-smoothstep(580.,850.,p.y));}
            var rain=0.;
            var veil=0.;
            if(h<.5 && f.front.y>0.){
                let field=rain_field(p.xz);
                if(field>0.){
                    let fall=p.xz+f.front.zw*(p.y/42.);
                    let bands=textureSampleLevel(shapes,linear_repeat,vec3f(fall.x,p.y*.11,fall.y)*vec3f(19.,8.,9.)/noise_span,0.);
                    let shaft=smoothstep(.28,.71,bands.r+.32*(bands.g-.48));
                    rain=field*f.front.y*(.00036+.00053*f.front.x)*(.48+1.1*shaft);
                    veil=rain*(1.-smoothstep(0.,.5,h));
                }
            }
            let haze=.000048*exp(-max(0.,p.y)*.00055)+veil;
            let shade=max(f.sky.x*f.sky.x*under_cloud(p.y),saturate(veil*3200.));
            var source=(haze*haze_light+veil*vec3f(.17,.11,-.04)*f.ambient.rgb)*mix(vec3f(1.),vec3f(.34,.33,.32),shade);
            let extinction=haze+fog+cloud_extinction*mass;
            var visibility=1.;
            if(fog+mass>0. || p.y<base+thickness){
                let light=illumination(p);
                let ground=terrain_light(f.eye.xyz+t*d);
                let sunlit=ground*(.78*light.x+.22*light.y);
                visibility=sunlit;
                if(veil>0. && light.x>0. && f.solar.y>0.){
                    let depth=1.-saturate(2.*h);
                    let column=max(0.,base-p.y)+.5*thickness*depth*depth*depth*(1.-.5*depth);
                    let direct=ground*light.x*exp(-rain*column/f.solar.y);
                    source+=veil*direct*bow;
                }
                let fog_light=vec3f(.21,.31,.46)*f.ambient.rgb*mix(1.,.36,shade)+warm*f.light.rgb*sunlit*(.24+.076*forward);
                source+=fog*fog_light;
                if(mass>0.){
                    source+=cloud_extinction*mass*cloud_light(p,h,light,ground,mu,mass,t);
                }
            }
            source+=haze*beam*visibility*(1.-.88*shade);
            let trans=exp(-extinction*step);
            let contribution=result.a*(1.-trans)*(cloud_extinction*mass/extinction);
            opacity+=contribution;
            parallax+=contribution/max(80.,t);
            result=vec4f(result.rgb+result.a*(1.-trans)*source/extinction,result.a*trans);
        }
        if(i==size.z-1u && result.a>.009){
            let far_volume=distant_clouds(eye,d,mu,jitter);
            result=vec4f(result.rgb+result.a*far_volume.rgb,result.a*far_volume.a);
        }
        if(i==size.z-1u && f.temporal.x!=0.){
            let distance=(opacity+.006)/(parallax+.006/far_air);
            let point=f.previous_world*vec4f(d*distance-vec3f(f.advection.x,0.,f.advection.y),1.);
            if(all(abs(point.xy)<vec2f(point.w))){
                let area=f.previous_cloud_width*vec2f(1.,.5625);
                let uv=.5+vec2f(.5,-.5)*point.xy/point.w;
                let old=previous_sky(clamp(uv*area,vec2f(.5),area-.5),area,vec3f(size));
                let change=max(abs(result.a-old.a),abs(result.g-old.g));
                result=mix(result,old,.46*(1.-smoothstep(.055,.34,change)));
            }
        }
        textureStore(air_out,vec3u(id,i),result);
        near=far;
    }
}

fn sky_cubic(at:vec2f,size:vec3f)->vec4f {
    let center=floor(at-.5)+.5;
    let t=at-center;
    let s=1.-t;
    let a=s*s*s/6.;
    let b=(4.-3.*t*t*(2.-t))/6.;
    let c=(4.-3.*s*s*(2.-s))/6.;
    let d=t*t*t/6.;
    let left=max(vec2f(.5),center-a/(a+b))/size.xy;
    let right=min(f.cloud_size-.5,center+1.+d/(c+d))/size.xy;
    let z=1.-.5/size.z;
    let w=c+d;
    let top=mix(textureSampleLevel(air,linear_repeat,vec3f(left,z),0.),
                textureSampleLevel(air,linear_repeat,vec3f(right.x,left.y,z),0.),w.x);
    let bottom=mix(textureSampleLevel(air,linear_repeat,vec3f(left.x,right.y,z),0.),
                   textureSampleLevel(air,linear_repeat,vec3f(right,z),0.),w.x);
    return mix(top,bottom,w.y);
}

fn medium(uv:vec2f,distance_m:f32)->vec4f {
    let size=vec3f(textureDimensions(air));
    let at=clamp((uv+f.temporal.yz*vec2f(.5,-.5))*f.cloud_size,vec2f(.5),f.cloud_size-.5);
    if(distance_m>=far_air && f.cloud_size.x<.6*f.right.w){return sky_cubic(at,size);}
    let xy=at/size.xy;
    let scaled=saturate(distance_m/far_air)*(size.z-1.)*(size.z-1.);
    let i=floor(sqrt(scaled));
    let z=i+(scaled-i*i)/(2.*i+1.);
    return textureSampleLevel(air,linear_repeat,vec3f(xy,(z+.5)/size.z),0.);
}

fn composite(color:vec3f,uv:vec2f,dist:f32)->vec3f {
    let volume=medium(uv,dist);
    return volume.rgb+volume.a*color+(1.-volume.a)*sheet_lightning(uv)+light_shafts(uv,dist);
}

// Lightning lights the cloud and rain around it. Adding it here, instead of in
// the marched volume, keeps the flash sharp in time.
fn sheet_lightning(uv:vec2f)->vec3f{
    if(f.storm.x<=0.){return vec3f(0.);}
    let clip=uv*vec2f(2.,-2.)+vec2f(-1.,1.);
    let d=normalize(f.look.xyz+clip.x*f.right.xyz+clip.y*f.up.xyz);
    let source=f.bolt.xyz+vec3f(0.,250.,0.)-f.eye.xyz;
    let near=1.-dot(d,normalize(source));
    return vec3f(.75,.86,1.2)*f.storm.x*(1.-.3*f.light.w)*(.045*f.sky.y+1.5*exp(-24.*near)+2.2*exp(-140.*near));
}
