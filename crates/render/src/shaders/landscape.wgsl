fn tile_fade(p:vec2f)->f32 {
    return smoothstep(5250.,7440.,distance(p,f.eye.xz));
}
fn subsidence(p:vec2f)->f32{
    let span=5.*period;
    let q=p+f.region-round((p+f.region)/span)*span;
    let inland=smoothstep(4900.,10500.,length(q));
    if(inland==0.){return 0.;}
    let a=q*(6.2831853/span);
    let bend=sin(a.x*4.+a.y*3.);
    let basin=sin(a.x*9.-a.y*5.+bend*2.)+.72*cos(a.y*13.+a.x*6.-bend)+.38*sin(a.x*23.+a.y*17.);
    return inland*max(0.,115.+155.*basin);
}
@group(0) @binding(37) var habitat:texture_2d<f32>;
@group(0) @binding(43) var canopy_height:texture_2d<f32>;
fn habitat_at(p:vec2f)->vec4f{
    return textureSampleLevel(habitat,linear_repeat,p/period+.50048828125,0.);
}

struct Biomes{
    base:vec3f,
    weights:vec3f,
    woodland:f32,
    wet:f32,
    warp:f32,
    shore:f32,
    snow:f32,
}
fn biomes(p:vec3f,n:vec3f,region:vec4f)->Biomes{
    let warp=region.b-.5;
    let fault=p.xz+vec2f(.37,-.28)*p.y+vec2f(59.,-33.)*warp;
    let veins=noise(fault*vec2f(.024,.037))-.5;
    let streak=.66*veins+.34*(noise(fault.yx*.117+veins)-.5);
    let moisture=saturate(region.r+.15*streak);
    let up=n.y+.17*warp+.115*streak;
    let height=p.y+115.*warp+64.*streak;
    var shore=-96.;
    var beach=0.;
    if(p.y<18.){
        let coast=textureSampleLevel(relief,linear_repeat,p.xz/period+.50048828125,0.).ba;
        shore=coast.x*255.-96.;
        let inland=-shore+17.*warp+7.*streak;
        let pocket=smoothstep(.936,.995,n.y)*(1.-smoothstep(8.,31.,inland));
        let deposit=max(coast.y,pocket)*(1.-smoothstep(22.,58.,inland));
        let outcrop=smoothstep(.45,.81,region.a+.85*streak+.45*warp);
        beach=deposit*(1.-.91*outcrop)*smoothstep(.86,.985,n.y)*(1.-smoothstep(5.,14.,p.y));
    }
    let marsh=smoothstep(.51,.76,moisture)*(1.-smoothstep(10.,56.,p.y))*smoothstep(.77,.96,up);
    let woodland=region.g;
    let alpine=smoothstep(380.,730.,height+110.*(1.-moisture)+85.*(region.a-.5));
    let turf=max(woodland,smoothstep(.62,.89,up)*(1.-alpine)*smoothstep(1.,11.,p.y))*smoothstep(1.,32.,-shore+9.*streak);
    let drift=height+95.*n.z+160.*(.5-region.a)+199.*streak;
    let snow=smoothstep(745.,865.,drift)*smoothstep(.52,.72,up+.27*streak+.11*smoothstep(990.,1250.,height));
    let damp=(1.-smoothstep(6.,19.,-shore+streak*3.))*(1.-smoothstep(.8,2.7,p.y));
    let point=p.xz-round((p.xz-f.eye.xz)/period)*period;
    let wet=max(max(max(damp*beach,1.-smoothstep(.15,1.9,p.y)),.57*marsh*(1.-beach)),.6*wetness(point)*(1.-snow));
    let gravel=mix(vec3f(.104,.106,.113),vec3f(.246,.215,.179),smoothstep(.46,.94,up)*(.55+.45*moisture));
    let stone=mix(gravel*(1.+.89*streak),vec3f(.83,.91,.98),snow);
    let grass=mix(vec3f(.247,.164,.065),vec3f(.095,.152,.052),smoothstep(.24,.71,moisture));
    var meadow=mix(grass,vec3f(.052,.094,.038),marsh);
    if(p.y<120. && turf>.01){
        let basin=mat2x2f(.8,.6,-.6,.8)*p.xz;
        let channel=basin+vec2f(52.,-38.)*warp+vec2f(12.,19.)*veins;
        let flow=noise(channel*vec2f(.006,.012));
        let depth=abs(flow-.48+.045*streak);
        let bank=(1.-smoothstep(.009,.049,depth))*smoothstep(.18,.61,moisture+.25*warp);
        let field=noise(channel.yx*vec2f(.014,.004)+flow);
        let dry=smoothstep(.48,.87,field+.42*streak+.25*(.54-moisture));
        let earth=smoothstep(.82,1.08,field+.52*veins+.32*streak);
        var cover=mix(meadow,vec3f(.203,.174,.084),.55*dry);
        cover=mix(cover,vec3f(.121,.092,.063),earth*.82);
        cover=mix(cover,vec3f(.037,.066,.033),bank*.8);
        meadow=mix(meadow,cover,1.-smoothstep(36.,120.,p.y));
    }
    let forest=mix(vec3f(.089,.122,.042),vec3f(.037,.072,.037),smoothstep(84.,440.,p.y));
    let lowland=mix(meadow,forest,woodland);
    let sand=mix(vec3f(.71,.524,.294),vec3f(.56,.443,.285),moisture);
    let albedo=mix(mix(stone,lowland,turf),sand,beach);
    let weights=vec3f((1.-turf)*(1.-beach),turf*(1.-beach),beach);
    let tint=(.75+.42*region.a)*(1.+.38*warp+.18*streak)*(1.-.52*wet);
    return Biomes(albedo*mix(tint,1.,snow*.87),weights,woodland,wet,warp,shore,snow);
}

struct Mountain {
    @builtin(position) clip:vec4f,
    @location(0) world:vec3f,
}
fn ridge_height(p:vec2f)->f32{
    let uv=p/period+.50048828125;
    let land=relief_height(uv);
    let bed=24.-127.5*textureSampleLevel(relief,linear_repeat,uv,0.).r;
    return land+min(0.,bed)-subsidence(p);
}
fn ridge_plane(p:vec2f,spacing:f32)->f32{
    let grid=p/spacing;
    let uv=fract(grid);
    let upper=uv.x+uv.y>1.;
    let origin=(floor(grid)+select(0.,1.,upper))*spacing;
    let delta=vec2f(select(spacing,-spacing,upper),0.);
    let weights=select(uv,1.-uv,upper);
    let h=ridge_height(origin);
    return h+dot(weights,vec2f(ridge_height(origin+delta),ridge_height(origin+delta.yx))-h);
}
@vertex fn mountain_grid(@builtin(vertex_index) index:u32)->Mountain{
    let cell=vec2u(index%497u,index/497u);
    let p=round(f.eye.xz/256.)*256.+(vec2f(cell)-248.)*128.;
    var h=ridge_height(p);
    if(((cell.x|cell.y)&1u)!=0u){
        let blend=smoothstep(10500.,12900.,distance(p,f.eye.xz));
        if(blend>0.){h=mix(h,ridge_plane(p,256.),blend);}
    }
    let world=vec3f(p.x,h,p.y);
    return Mountain(f.vp*vec4f(world,1.),world);
}
fn relief_height(uv:vec2f)->f32{
    return dot(textureSampleLevel(elevation,linear_repeat,uv,0.).rg,vec2f(1.,256.))*(255./16.);
}
fn ridge_light(p:vec3f,radius:f32,footprint:f32)->vec3f{
    let uv=p.xz/period+.50048828125;
    let ground=textureSampleLevel(elevation,linear_repeat,uv,0.);
    var slope=(ground.ba*255.-128.)/64.;
    if(footprint<58.){
        let dx=vec2f(1./1024.,0.);
        let fine=vec2f(relief_height(uv-dx)-relief_height(uv+dx),
                       relief_height(uv-dx.yx)-relief_height(uv+dx.yx))/32.;
        slope=mix(fine,slope,smoothstep(12.,58.,footprint));
    }
    let coast=textureSampleLevel(relief,linear_repeat,uv,0.);
    let h=dot(ground.rg,vec2f(1.,256.))*(255./16.);
    let measured=h+min(0.,24.-127.5*coast.r)-subsidence(p.xz);
    let correction=smoothstep(1750.,4500.,max(radius,abs(f.eye.y-p.y)));
    let overhead=smoothstep(.18,.72,f.eye.y/max(1.,radius));
    if(mix(p.y,measured,correction*overhead)<0.){discard;}
    let altitude=max(0.,mix(p.y,measured,correction));
    let region=habitat_at(p.xz);
    let face_normal=normalize(vec3f(slope.x,1.,slope.y));
    let rock=max(smoothstep(340.,720.,altitude+130.*(.5-region.r)),1.-smoothstep(.55,.9,face_normal.y));
    let strata=(p.xz+vec2f(.29,-.63)*p.y+vec2f(72.,-48.)*(region.b-.5))/period;
    let lod=log2(max(.25,footprint)*1024./period);
    let fracture=textureSampleLevel(maps,linear_repeat,strata*15.,16,lod+3.6).rgb*2.-1.;
    let texture_uv=mat2x2f(23.,17.,-17.,23.)*strata;
    let grit=textureSampleLevel(maps,linear_repeat,texture_uv,17,lod+4.45).rgb*2.-1.;
    let face_uv=(p.xz+vec2f(-.65,.24)*p.y+vec2f(-37.,22.)*(region.b-.5))/period;
    let crag=textureSampleLevel(maps,linear_repeat,face_uv*12.,0,lod+3.2).rgb;
    let seams=clamp(dot(pow(crag,vec3f(2.2)),vec3f(1.44,2.31,4.17))-1.,-.68,.58);
    let texture_height=.21*fracture.z+.47*grit.z+.85*seams;
    let relief_strength=mix(.2,.84,rock);
    let normal=normalize(vec3f(slope.x,1.,slope.y)+relief_strength*
        vec3f(fracture.x+.6*grit.x,0.,fracture.y+.6*grit.y));
    let drift=altitude+120.*face_normal.z+135.*(.5-region.a)+185.*texture_height;
    let snow=smoothstep(765.,910.,drift)*smoothstep(.53,.79,face_normal.y+.17*texture_height);
    let grass=mix(vec3f(.132,.109,.057),vec3f(.061,.091,.042),region.r);
    let woods=mix(grass,vec3f(.024,.053,.033),region.g);
    let stone=mix(vec3f(.084,.086,.089),vec3f(.19,.174,.148),face_normal.y);
    let beach=(1.-smoothstep(1.,10.,altitude))*smoothstep(.82,.99,face_normal.y);
    let soil=mix(mix(woods,stone,rock),vec3f(.32,.25,.154),beach);
    let grain=clamp(.8+.43*region.b+texture_height,.38,1.62);
    let albedo=mix(soil*grain,vec3f(.71,.79,.87),snow);
    let open_sky=clamp(.54+.71*region.a+.21*texture_height,.28,1.);
    let fill=vec3f(.30,.40,.54)*sky_fill(face_normal,altitude)*open_sky*(.42+.58*face_normal.y);
    let visibility=dot(illumination(moving(vec3f(p.x,altitude,p.z))),vec2f(.72,.28));
    let shadow=smoothstep(-24.,0.,h-coast.g*2040.);
    let sun=visibility*shadow*saturate(dot(normal,f.key.xyz))*smoothstep(-.19,.16,dot(face_normal,f.key.xyz));
    let direct=mix(vec3f(2.35,1.78,1.28),vec3f(1.93,1.87,1.75),smoothstep(.14,.5,f.key.y));
    let lit=albedo*(fill+direct*sun_at(altitude)*sun);
    let extra=max(0.,length(p-f.eye.xyz)-far_air);
    let haze=1.-exp(-extra*.000048*exp(-altitude*.00055));
    return mix(lit,vec3f(.148,.285,.54)*skylight(altitude),haze);
}
@fragment fn mountain_surface(v:Mountain)->ScenePixel{
    let ray=v.world-f.eye.xyz;
    let radius=length(ray.xz);
    let footprint=max(length(dpdx(v.world)),length(dpdy(v.world)));
    if(v.world.y< -100. || radius<7440. || radius>=31000.){discard;}
    let dist=length(ray);
    var col=ridge_light(v.world,radius,footprint);
    if(radius>23000.){
        col=mix(col,distant_sky(ray/dist),smoothstep(23000.,31000.,radius));
    }
    let uv=v.clip.xy/vec2f(f.right.w,f.up.w);
    return ScenePixel(vec4f(composite(col,uv,min(dist,far_air)),0.),1./v.clip.w);
}
fn landscape(p:vec3f,n:vec3f,view:vec3f,dist:f32,beam:f32,px:vec3f,py:vec3f,habitat_data:vec4f,horizon:vec2f)->vec3f{
    let region=biomes(p,n,habitat_data);
    let d=dist/f.scenery_scale;
    let footprint=max(length(px),length(py));
    let sky=sky_fill(n,p.y);
    let sunlight=sun_at(p.y);
    let bounce=horizon.y*mix(vec3f(.73,.78,.49),vec3f(1.05,.97,.87),smoothstep(260.,710.,p.y));
    var ambient=sky*(vec3f(.32,.425,.565)*horizon.x+bounce*.5)+bounce*.68*sunlight*(1.-gloom(p.y));
    var sun=beam;
    var albedo=region.base;
    if(p.y>6. && p.y<650. && region.woodland>0.){
        let uv=p.xz/period+.5;
        let lod=clamp(log2(max(1.,footprint*.19)),0.,4.);
        let crown=textureSampleLevel(canopy_height,linear_repeat,uv,lod).r;
        let canopy=smoothstep(.04,.72,crown);
        let overhead=saturate(dot(n,f.key.xyz)/max(.2,n.y));
        let reach=f.key.xz/(period*max(.27,overhead));
        let shadow=max(textureSampleLevel(canopy_height,linear_repeat,uv+reach*5.,lod).r,
                       textureSampleLevel(canopy_height,linear_repeat,uv+reach*10.,lod).r);
        let far=smoothstep(550.,1850.,d);
        let woods=smoothstep(0.,.12,region.woodland);
        let stand=textureSampleLevel(canopy_height,linear_repeat,uv, max(2.4,lod)).r;
        let connected=smoothstep(.035,.35,stand)*far*woods;
        let shade=mix(smoothstep(.06,.62,shadow),.42+.32*canopy,connected);
        sun*=1.-.81*shade*woods;
        ambient*=1.-.52*canopy*(1.-far)*woods;
        albedo=mix(albedo,vec3f(.039,.074,.033)*(.74+.48*canopy+.32*region.warp),connected);
    }
    let distant=albedo*(ambient*(.42+.58*n.y)+vec3f(2.35,1.8,1.22)*sunlight*saturate(dot(n,f.key.xyz))*sun);
    if(f.eye.y<0. || d>=3650.){return distant;}
    let visibility=(1.-smoothstep(1780.,3650.,d))*(1.-smoothstep(8.,25.,footprint));
    if(visibility<=0.){return distant;}
    let close=(1.-smoothstep(240.,910.,d))*(1.-smoothstep(.73,4.3,footprint));
    let q=p+vec3f(41.,12.,29.)*region.warp;
    var grain=vec3f(1.);
    var arm=vec3f(.95,.85,0.);
    var bump=vec3f(0.);
    if(region.weights.x>.01){
        var weights=max(pow(abs(n),vec3f(4.))-.032,vec3f(0.));
        weights*=region.weights.x/dot(weights,vec3f(1.));
        for(var axis=0;axis<3;axis++){
            let w=weights[axis];
            if(w<.01){continue;}
            var uv=q.xz;
            var dx=px.xz;
            var dy=py.xz;
            if(axis==0){uv=q.zy*vec2f(1.,-1.);dx=px.zy*vec2f(1.,-1.);dy=py.zy*vec2f(1.,-1.);}
            if(axis==2){uv=q.xy*vec2f(1.,-1.);dx=px.xy*vec2f(1.,-1.);dy=py.xy*vec2f(1.,-1.);}
            let rock=ground(uv/122.,0,dx/122.,dy/122.);
            let strata=mat2x2f(.93,.37,-.37,.93);
            let bedding=transpose(strata)*bump_at(strata*uv.yx/427.,0,strata*dx.yx/427.,strata*dy.yx/427.);
            var tilt=rock.normal.xy+.97*bedding.yx;
            var ratio=rock.base*vec3f(4.32,6.94,12.5)*terrain_detail(uv/122.,0,dx/122.,dy/122.);
            if(f.epic>0.){
                let fault=detail_scan(strata*uv,16,strata*dx,strata*dy,265.);
                let crags=detail_scan(uv,17,dx,dy,68.);
                let fracture=.59*fault.z+.41*crags.z;
                tilt+=transpose(strata)*fault.xy*.89+.72*crags.xy;
                ratio*=max(.31,1.+fracture);
                arm.r-=w*.38*max(0.,-fracture);
                grain+=w*region.snow*vec3f(.52*min(fracture+.09,0.));
            }
            if(close>0.){
                let fine=grain_scan(uv.yx/14.,0,dx.yx/14.,dy.yx/14.);
                tilt+=.7*close*fine.yx;
                ratio*=mix(1.,clamp(fine.z,.51,1.6),close*.74);
                let chips=micro_surface(17,uv*.61,dx*.61,dy*.61);
                tilt+=.51*chips.xy;
                ratio*=1.+.34*chips.z;
            }
            ratio*=clamp(1.+.78*bedding.y,.5,1.5);
            grain+=w*(clamp(ratio,vec3f(.32),vec3f(2.3))-1.)*(1.-.89*region.snow);
            arm+=w*(rock.arm-vec3f(.95,.85,0.));
            if(axis==0){bump+=w*vec3f(0.,tilt.y,tilt.x);}
            else if(axis==1){bump+=w*vec3f(tilt.x,0.,-tilt.y);}
            else{bump+=w*vec3f(tilt.x,tilt.y,0.);}
        }
    }
    if(region.weights.y>.01){
        let grass=scattered_scan(q.xz/97.,3,px.xz/97.,py.xz/97.);
        var tint=clamp(grass.z,.47,1.61);
        var tilt=grass.xy;
        let debris=smoothstep(.12,.32,1.-n.y+region.warp*.16)*smoothstep(28.,105.,p.y);
        albedo=mix(albedo,vec3f(.155,.137,.112),region.weights.y*debris*smoothstep(.71,1.32,tint));
        if(f.epic>0.){
            let rock=detail_scan(q.xz,17,px.xz,py.xz,229.);
            let scrub=detail_scan(p.xz,18,px.xz,py.xz,37.);
            let exposure=smoothstep(.04,.48,1.-n.y+region.warp*.28+rock.z*.18);
            tilt+=.42*scrub.xy+rock.xy*(.37+.65*exposure);
            tint*=max(.38,1.+.54*rock.z+.37*scrub.z);
            let scree=exposure*smoothstep(.29,.8,rock.z);
            albedo=mix(albedo,vec3f(.18,.16,.134),region.weights.y*scree);
            if(close>0.){
                let blades=detail_scan(p.zx,18,px.zx,py.zx,3.1);
                tilt+=.64*blades.yx*close;
                tint*=1.+.65*blades.z*close;
            }
        }
        if(close>0.){
            let rot=mat2x2f(.8,.6,-.6,.8);
            let turf=scattered_scan(rot*p.xz/12.,3,rot*px.xz/12.,rot*py.xz/12.);
            tilt+=close*transpose(rot)*turf.xy;
            tint*=mix(1.,clamp(turf.z,.58,1.54),close*.72);
            let leaves=micro_surface(18,p.xz*.67,px.xz*.67,py.xz*.67);
            tilt+=.58*leaves.xy;
            tint*=1.+.51*leaves.z;
        }
        let w=region.weights.y;
        grain+=w*(tint-1.);
        arm+=w*vec3f(.37*grass.a-.32,-.04,0.);
        bump+=w*vec3f(tilt.x,0.,-tilt.y);
    }
    if(region.weights.z>.01){
        let sand=scattered_scan(p.xz/53.,6,px.xz/53.,py.xz/53.);
        let w=region.weights.z;
        let ripples=sin(6.5*region.shore+2.6*noise(p.xz*.35))*(1.-smoothstep(.1,.55,footprint));
        grain+=w*(clamp(sand.z,.52,1.6)-1.)*.3+w*ripples*.047;
        arm+=w*vec3f(sand.a-.95,-.01,0.);
        bump+=.45*w*vec3f(sand.x,0.,-sand.y);
        if(close>0.){
            let shells=grain_scan(p.zx/4.7,6,px.zx/4.7,py.zx/4.7);
            let grit=micro_surface(19,p.xz*1.4,px.xz*1.4,py.xz*1.4);
            grain+=w*(.41*close*(clamp(shells.z,.5,1.6)-1.)+.32*grit.z);
            let slope=close*.48*shells.yx+.46*grit.xy;
            bump+=w*vec3f(slope.x,0.,-slope.y);
            if(footprint<.055){
                let grains=micro_surface(19,p.zx*6.2,px.zx*6.2,py.zx*6.2);
                grain+=w*.42*grains.z;
                bump+=w*.41*vec3f(grains.y,0.,-grains.x);
            }
        }
        if(f.epic>0.){
            let tidal=detail_scan(p.xz,19,px.xz,py.xz,84.);
            let cobbles=detail_scan(p.zx,17,px.zx,py.zx,11.);
            let ledge=smoothstep(.42,.81,noise(p.xz/37.)+.36*tidal.z)*(1.-.81*w);
            let crust=w*(.25+.75*ledge);
            albedo=mix(albedo,vec3f(.121,.099,.068),.75*w*ledge);
            bump+=crust*vec3f(tidal.x+cobbles.y,0.,-tidal.y-cobbles.x);
            grain+=crust*(.48*tidal.z+.36*cobbles.z);
        }
    }
    let normal=normalize(n+mix(.74,.13,region.snow)*(bump-dot(n,bump)*n));
    let blades=smoothstep(.22,.72,region.weights.y)*(1.-f.sky.z);
    let rough=clamp(max(arm.g*(1.-.58*region.wet),.92*blades),.19,1.);
    let nl=saturate(dot(normal,f.key.xyz))*smoothstep(-.17,.21,dot(n,f.key.xyz));
    let fill=ambient*(.42+.58*normal.y);
    let color=albedo*max(grain,vec3f(.12));
    let reflected=sunlight_brdf(color,normal,view,rough,arm.b,nl,sunlight);
    let diffuse_grass=color*vec3f(2.45,1.87,1.26)*sunlight*nl;
    var lit=color*(fill*mix(arm.r,1.,region.snow)+local_light(p,normal))+sun*mix(reflected,diffuse_grass,.92*blades);
    return mix(distant,lit,visibility);
}

struct Ground {
    @builtin(position) clip:vec4f,
    @location(0) world:vec3f,
    @location(1) normal:vec3f,
    @location(2) local:vec3f,
    @location(3) horizon:vec2f,
    @location(4) habitat:vec4f,
}
@vertex fn ground_grid(@location(0) p:vec3f,@location(1) n:vec3f,@location(2) c:vec4f,
                    @location(3) uv:vec2f,@location(5) params:vec4u,
                    @builtin(instance_index) instance:u32)->Ground{
    let id=instance&31u;
    let offset=(vec2f(f32((id-1u)%3u),f32((id-1u)/3u))-1.)*period;
    var local=p;
    var normal=n;
    let level=(instance>>5u)&7u;
    if(params.z==level+1u){
        let blend=f32(instance>>8u)/65535.;
        let height=f32(params.x+256u*params.y)/16.-128.;
        let slope=(uv*65535.-32768.)/32.;
        local.y=mix(p.y,height,blend);
        normal=mix(n,vec3f(slope.x,n.y,slope.y),blend);
    }
    local.y-=subsidence(local.xz+offset);
    let radius=distance(local.xz+offset,f.eye.xz);
    if(radius>5550. && p.y> -124.){
        local.y=mix(local.y,ridge_plane(local.xz+offset,128.),smoothstep(5550.,7050.,radius));
    }
    let point=local+vec3f(offset.x,0.,offset.y);

    return Ground(f.vp*vec4f(point,1),point,normal,local,c.rg,habitat_at(p.xz));
}

@fragment fn ground_surface(v:Ground)->ScenePixel{
    let dist=distance(v.world,f.eye.xyz);
    let rgb=composite(shade_ground(v,dist),v.clip.xy/vec2f(f.right.w,f.up.w),dist);
    return ScenePixel(vec4f(rgb,0.),1./v.clip.w);
}

@fragment fn ground_mirror(v:Ground)->@location(0) vec4f{
    if(v.world.y<0.){discard;}
    let fade=tile_fade(v.world.xz);
    if(fade>=1.){discard;}
    let normal=normalize(v.normal);
    let soil=biomes(v.local,normal,v.habitat);
    let col=land_light(soil.base,normal,direct_light(v.world),v.world.y);
    let dist=distance(v.world,f.eye.xyz);
    let behind=dist*v.world.y/max(.1,v.world.y-f.eye.y);
    let fog=1.-exp(-behind*.000113);
    let color=vec4f(mix(col,mist_light(),fog),1.);
    if(fade>0.){return mix(color,mirror_background(v.clip.xy),fade);}
    return color;
}
