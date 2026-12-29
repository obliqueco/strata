struct Ray { @builtin(position) pos:vec4f, @location(0) direction:vec3f }
@vertex fn screen(@builtin(vertex_index) index:u32)->Ray{
    let p=vec2f(f32((index<<1u)&2u),f32(index&2u))*2.-1.;
    return Ray(vec4f(p,1,1),f.look.xyz+f.right.xyz*p.x+f.up.xyz*p.y);
}

fn stratosphere()->f32{
    return smoothstep(3500.,18500.,f.eye.y);
}

fn horizon_sine()->f32{
    let h=max(0.,f.eye.y);
    return sqrt(h*(12742000.+h))/(6371000.+h);
}

fn sun_at(y:f32)->vec3f{
    let part=saturate((vec4f(y)-vec4f(0.,500.,1500.,3000.))*vec4f(f.climb[0].w,f.climb[1].w,f.climb[2].w,f.climb[3].w));
    return f.light.rgb+part.x*f.climb[0].rgb+part.y*f.climb[1].rgb+part.z*f.climb[2].rgb
        +part.w*f.climb[3].rgb+saturate((y-6000.)*f.climb[4].w)*f.climb[4].rgb;
}

fn sky_fill(n:vec3f,y:f32)->vec3f{
    let facing=dot(n.xz,normalize(f.solar.xz));
    return skylight(y)*(1.+f.sky_contrast.rgb*facing*(1.-gloom(y)));
}

fn sky_radiance(up:f32,mu:f32)->vec3f{
    let uv=vec2f(11.*pow(saturate(.5-.5*mu),1./3.),15.*sqrt(saturate(up)));
    let cell=min(vec2u(uv),vec2u(10,14));
    let t=uv-vec2f(cell);
    let i=cell.x+12u*cell.y;
    let a=mix(f.dome[i].rgb,f.dome[i+1u].rgb,t.x);
    let b=mix(f.dome[i+12u].rgb,f.dome[i+13u].rgb,t.x);
    let day=smoothstep(-.14,-.04,f.solar.y);
    let night=mix(mist,vec3f(.022,.159,.431),smoothstep(0.,.55,up))*f.ambient.rgb;
    let air=exp(-max(0.,abs(f.eye.y)-12000.)*.00013*smoothstep(0.,.18,up));
    return mix(night,mix(a,b,t.y),day)*air;
}

fn horizon_light(d:vec3f)->vec3f{
    return mix(sky_radiance(0.,dot(d,f.solar.xyz)),mist_light(),gloom(f.eye.y));
}

fn sky(d:vec3f)->vec3f{
    let dip=horizon_sine();
    let up=saturate((d.y+dip)/(1.+dip));
    let mu=dot(d,f.solar.xyz);
    let clear=sky_radiance(up,mu);
    let moon=saturate(-mu);
    let moonlight=vec3f(.8,.9,1.)*f.light.w*(.05*pow(moon,900.)+.006*pow(moon,60.));
    let overcast=mix(mist,vec3f(.36,.425,.48),up)*skylight(f.eye.y);
    return mix(clear+moonlight,overcast,gloom(f.eye.y));
}

fn solar_beam()->vec3f{
    return sun_at(f.eye.y)*vec3f(.875,.668,.5)*smoothstep(-.068,-.06,f.solar.y);
}

fn solar_disc(d:vec3f)->vec3f{
    let disc=1.-smoothstep(.003974,.005376,length(d-f.solar.xyz));
    return 60.*solar_beam()*disc*(1.-gloom(f.eye.y));
}

// The moon and stars, seen directly. The sea is too rough to mirror them.
// Stars sit in the cells of a grid around the camera, drawn no smaller than a
// pixel so that they do not flicker.
fn stars(d:vec3f)->vec3f{
    if(f.light.w<=.02 || d.y<-.02){return vec3f(0.);}
    let clear=f.light.w*(1.-gloom(f.eye.y));
    let moon=smoothstep(.99990,.99992,dot(d,-f.solar.xyz));
    if(moon>0.){return vec3f(.8,.9,1.)*moon*clear;}
    // Turn the grid away from the compass, so its rows never line up.
    let q=mat3x3f(.36,.48,-.8,-.8,.6,0.,.48,.64,.6)*d*95.;
    let cell=floor(q);
    let seed=lattice(vec3i(cell),1024);
    let bright=pow(hash(seed.xy*917.+seed.z),7.);
    let offset=q-cell-(.17+.66*seed);
    let pixel=95.*2.*length(f.up.xyz)/f.up.w;
    let size=max(.045,.8*pixel);
    let shine=exp(-dot(offset,offset)/(size*size))*(.05+1.5*bright)*step(.45,seed.x);
    let color=mix(vec3f(.72,.84,1.),vec3f(1.,.86,.7),seed.y);
    return color*shine*f.light.w*clear*smoothstep(-.02,.16,d.y);
}

fn high_country(d:vec3f,dist:f32,water:vec3f)->vec3f{
    let p=f.eye.xz+d.xz*dist;
    let q=(p+f.region)*.000022;
    let reach=length(d.xz)*dist;
    var height=-120.;
    if(reach>24000.){
        let shelf=fbm(q+vec2f(.76,.43)*noise(q*3.1));
        height=mix(height,1900.*(shelf-.54),smoothstep(24000.,42000.,reach));
    }
    let coastline=smoothstep(-12.,14.,height);
    let shoal=vec3f(.014,.23,.26)*exp(-abs(height)*.029)*f.ambient.rgb;
    let normal=normalize(vec3f(d.x*dist,6371000.+f.eye.y+d.y*dist,d.z*dist));
    let glint=pow(saturate(dot(reflect(d,normal),f.key.xyz)),115.);
    let ocean_light=water+shoal+vec3f(2.6,1.94,1.15)*f.light.rgb*glint*(.48+noise(q*65.));
    let land=mix(vec3f(.046,.103,.048),vec3f(.27,.23,.135),smoothstep(20.,610.,height));
    let surface=mix(ocean_light,land*(.58+.86*noise(q*21.))*(.4*f.ambient.rgb+.6*f.light.rgb),coastline);
    let nearby=f.front.x*(1.-smoothstep(35000.,51000.,dist));
    if(nearby<=0.){return surface;}
    let light=illumination(moving(vec3f(p.x,0.,p.y)));
    return surface*(1.-.66*nearby*(1.-light.y));
}

fn cloud_banks(d:vec3f,earth:vec3f,incidence:f32)->vec3f{
    let h=f.eye.y-2100.;
    let slope=sqrt(incidence*incidence+2100.*12744100./pow(6371000.+f.eye.y,2.));
    let t=h*(12746200.+f.eye.y)/((6371000.+f.eye.y)*(slope-d.y));
    let fade=smoothstep(39000.,72000.,t)*(1.-smoothstep(180000.,465000.,t))*smoothstep(0.,.026,incidence);
    if(fade<=0.){return earth;}
    let p=(moving(f.eye.xyz).xz+t*d.xz)*.000048;
    let curl=fbm(p*.6);
    let q=p+vec2f(curl,-curl)*1.6;
    let mass=fbm(q)+.18*fbm(q*6.4);
    let coverage=smoothstep(.45,.7,mass+.28*(curl-.5)+.5*f.sky.x);
    let rim=saturate(.56+3.*(mass-fbm(q+f.key.xz*.12)-.09));
    let lit=mix(vec3f(.34,.48,.68)*f.ambient.rgb,vec3f(1.32,1.22,1.04)*sun_at(2100.),rim);
    let bank=mix(horizon_light(d),lit,exp(-t*.000008));
    return mix(earth,bank,coverage*fade);
}

fn distant_sky(d:vec3f)->vec3f {
    var col=sky(d);
    let dip=horizon_sine();
    if(d.y < -dip){
        let incidence=sqrt(max(0.,d.y*d.y-dip*dip));
        let dist=(6371000.+f.eye.y)*dip*dip/(-d.y+incidence);
        let haze=exp(-max(0.,dist-15000.)*.000028);
        let reflected=min(sky(vec3f(d.x,-d.y,d.z)),vec3f(1.45,1.32,1.22));
        let water=vec3f(.026,.098,.192)*skylight(f.eye.y)+.037*reflected;
        let air_mass=.105/max(.015,incidence);
        let transmission=exp(-air_mass*vec3f(.52,.91,1.65));
        let scatter=mix(horizon_light(d),vec3f(.14,.36,.68)*f.ambient.rgb,smoothstep(0.,.14,incidence));
        let local=mix(col,water,haze*smoothstep(.008,.135,incidence));
        col=local;
        if(f.eye.y>3500.){
            let earth=mix(scatter,high_country(d,dist,water),transmission);
            col=mix(local,cloud_banks(d,earth,incidence),smoothstep(3500.,13500.,f.eye.y));
        }
    }
    return col;
}

@fragment fn atmosphere(v:Ray)->ScenePixel{
    return background(v);
}
fn background(v:Ray)->ScenePixel{
    let d=normalize(v.direction);
    let uv=v.pos.xy/vec2f(f.right.w,f.up.w);
    let dist=max(.01,f.eye.y)/max(.000001,-d.y);
    if(d.y>=0. || dist>far_air){return ScenePixel(vec4f(composite(distant_sky(d)+solar_disc(d)+stars(d),uv,far_air),0.),0.);}
    let p=f.eye.xz+dist*d.xz;
    let col=sea_color(d,dist,vec3f(p.x,0.,p.y),vec3f(0));
    return ScenePixel(vec4f(composite(col,uv,dist),0.),dist/length(v.direction));
}
