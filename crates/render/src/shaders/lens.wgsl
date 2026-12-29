struct Glare {
    @builtin(position) pos:vec4f,
    @location(0) local:vec2f,
    @location(1) @interpolate(flat) energy:vec3f,
    @location(2) @interpolate(flat) field:vec2f,
    @location(3) @interpolate(flat) image:vec4f,
    @location(4) @interpolate(flat) housing:vec4f,
    @location(5) @interpolate(flat) stops:vec4f,
}

fn solar_sample(uv:vec2f)->vec2f {
    let at=rendered(uv);
    let pixel=vec2i(at*vec2f(textureDimensions(hdr)));
    if(textureLoad(motion,pixel,0).x!=0.){return vec2f(0.);}
    return vec2f(saturate((filtered(at).r-1.65)/29.),1.);
}

fn solar_power(source:vec2f,sensor:vec2f,depth:f32)->f32 {
    let margin=(.5-abs(source))*sensor;
    let edge=min(margin.x,margin.y);
    if(edge<=-.14){return 0.;}
    let center=source+.5;
    let disk=.003/(sensor*depth);
    let a=vec2f(disk.x,0.);
    let b=vec2f(0.,disk.y);
    let samples=.2*(solar_sample(center)+solar_sample(center+a)+solar_sample(center-a)
        +solar_sample(center+b)+solar_sample(center-b));
    var power=samples.x;
    if(edge<.01){
        let outside=illumination(moving(f.eye.xyz)).x*samples.y;
        power=mix(outside,power,smoothstep(.003,.01,edge));
    }
    return power*smoothstep(-.14,0.,edge)*depth*depth;
}

@vertex fn flare_bounds(@builtin(vertex_index) i:u32,
    @location(0) image:vec4f,@location(1) flux:vec4f,
    @location(2) housing:vec4f,@location(3) stops:vec4f)->Glare {
    var out:Glare;
    out.pos=vec4f(-2.,-2.,0.,1.);
    let clip=f.vp*vec4f(f.solar.xyz,0.);
    if(clip.w<=0.){return out;}
    let sensor=2.*vec2f(length(f.right.xyz),length(f.up.xyz));
    let source=clip.xy/clip.w*vec2f(.5,-.5);
    let strength=solar_power(source,sensor,clip.w);
    if(strength<.002){return out;}
    let jitter=f.temporal.yz*vec2f(.5,-.5);
    let field=(source+jitter)*sensor;
    var p=corner(i);
    var at=field+p;
    let beam=solar_beam();
    let tint=beam/max(.18,max(beam.x,max(beam.y,beam.z)));
    out.energy=tint*strength;
    if(image.x!=0.){
        p*=1.5;
        at=field*image.y+p*image.x;
        out.energy=flux.rgb*strength*tint;
    }
    out.pos=vec4f((at/sensor-jitter)*vec2f(2.,-2.),0.,1.);
    out.local=p;
    out.field=field;
    out.image=image;
    out.housing=housing;
    out.stops=stops;
    return out;
}

const blade_step=3.14159265/7.;
const blade_angle=.173;

fn sun_glare(p:vec2f)->vec3f {
    let r=length(p);
    let rr=r*r;
    let veil=.024/(1.+15.*rr)+.17/(1.+220.*rr)+3.7/(1.+5900.*rr);
    var light=vec3f(1.,.89,.78)*veil*(1.-smoothstep(.65,1.,r));
    if(r<.24){
        light+=vec3f(1.,.89,.76)*25.*exp(-3950.*rr);
        let angle=atan2(p.y,p.x+.000001)-blade_angle;
        let blade=round(angle/blade_step);
        let variation=cos(4.*blade*blade_step+.4)*.44+.27*sin(6.*blade*blade_step);
        let offset=angle-blade*blade_step-.013*sin(6.*blade*blade_step);
        let across=offset*r/(.0027+.009*r);
        let line=exp(-across*across)+.24*exp(-.11*across*across);
        let falloff=1.9*(1.+variation)/(1.+1160.*rr)*exp(-102.*rr);
        let fan=.048*(1.+.4*cos(48.*angle)+.3*cos(82.*angle+1.));
        light+=vec3f(1.,.91,.78)*(line+fan)*falloff*(1.-smoothstep(.16,.24,r));
    }
    return light;
}

fn pupil_limit(p:vec2f,field:vec2f,planes:vec4f)->f32 {
    return max(length(p*planes.x+field*planes.y),length(p*planes.z+field*planes.w));
}

@fragment fn flare(v:Glare)->@location(0) vec4f {
    if(v.image.x==0.){return vec4f(v.energy*sun_glare(v.local),0.);}
    let along=dot(v.field,v.local);
    let p=v.local+v.field*(.6*along+.14*dot(v.local,v.local)*sign(v.image.x));
    let r=length(p);
    let housing=pupil_limit(p,v.field,v.housing);
    let stops=pupil_limit(p,v.field,v.stops);
    let visible=1.-smoothstep(.89,1.11,max(housing,stops));
    let sector=(atan2(p.y,p.x+.000001)-blade_angle)/(2.*blade_step);
    let iris=r*mix(1.,cos((sector-round(sector))*(2.*blade_step)),.56);
    let shift=dot(p*v.image.z+v.field*v.image.w,p/max(.001,r));
    let d=iris+vec3f(.8,0.,-1.2)*clamp(shift,-.17,.17);
    let blur=clamp(.00465/abs(v.image.x)+.065,.08,.42);
    let mask=1.-smoothstep(vec3f(1.-blur),vec3f(1.+blur),d);
    let rim=(d-.92)/(blur+.04);
    let light=mask*(.69+.18*r*r+.42*exp(-rim*rim))*max(.1,1.-along*sign(v.image.x));
    return vec4f(v.energy*visible*light,0.);
}

struct Deposit {
    @builtin(position) pos:vec4f,
    @location(0) local:vec2f,
    @location(1) @interpolate(flat) size:vec2f,
    @location(2) @interpolate(flat) flow:vec4f,
    @location(3) @interpolate(flat) key:vec2f,
}

@vertex fn mark_bounds(@builtin(vertex_index) i:u32,@location(0) center:vec4f,
                       @location(1) flow:vec4f)->Deposit {
    let aspect=vec2f(length(f.up.xyz)/length(f.right.xyz),1.);
    if(flow.w==2.){
        // The wet track behind a running drop. Flow holds its whole length.
        let q=corner(i);
        let long=max(.0001,length(flow.xy));
        let ahead=flow.xy/long;
        let offset=-.5*(1.-q.x)*flow.xy+q.y*center.z*vec2f(-ahead.y,ahead.x);
        let uv=center.xy+offset*aspect;
        return Deposit(vec4f((uv-.5)*vec2f(2.,-2.),0.,1.),q,center.zw,flow,vec2f(-ahead.y,ahead.x));
    }
    let p=corner(i)*1.65;
    let uv=center.xy+p*center.z*aspect;
    let key=vec2f(dot(f.key.xyz,normalize(f.right.xyz)),-dot(f.key.xyz,normalize(f.up.xyz))-.9);
    return Deposit(vec4f((uv-.5)*vec2f(2.,-2.),0.,1.),p,center.zw,flow,key/max(.001,length(key)));
}

@fragment fn glass(v:Deposit)->@location(0) vec4f {
    let size=vec2f(textureDimensions(hdr));
    let uv=v.pos.xy/size;
    let seed=v.flow.z;
    let flow=v.flow.xy;
    let dir=flow/max(.0001,length(flow));
    let along=dot(dir,v.local);
    let stretch=min(.33,length(flow)*1.7);
    let p=v.local-dir*along*stretch;
    let ripple=noise(p*2.6+seed*151.)-.5;
    let r=length(p);
    let fade=v.size.y;
    if(v.flow.w==2.){
        let taper=.5+.5*v.local.x;
        let s=taper*length(flow);
        let broken=smoothstep(.27,.68,noise(vec2f(s*129.,seed*77.))+.33*taper);
        let bend=.5*(1.-taper)*sin(137.*s+seed*36.);
        let across=(v.local.y+bend)/(.16+.46*taper+.19*broken);
        if(abs(across)>=1.){discard;}
        let bent=filtered(rendered(uv-v.key*across*v.size.x*1.65*size.y/size));
        let shine=bent*(.93+.34*across)+.06*sqrt(skylight(f.eye.y))*(1.-across*across);
        let cover=(1.-smoothstep(.44,1.,abs(across)))*taper*broken*fade*.68;
        return vec4f(shine*cover*vignette(uv),cover);
    }
    if(v.flow.w==0.){
        let grain=noise(p*4.+seed*91.);
        let edge=r+.16*ripple;
        let dust=1.-smoothstep(.06,1.22,edge);
        let peripheral=.48+.52*smoothstep(.1,.39,length(uv-.5));
        let alpha=dust*(.18+.12*grain)*fade*peripheral;
        let powder=vec3f(.32+.16*seed+.08*edge);
        return vec4f(powder*alpha,alpha);
    }
    let warp=vec2f(ripple,noise(p*1.8+seed*87.)-.5);
    let q=p*(1.+clamp(-along,-.8,.8)*stretch*.37)+warp*(.14+.12*seed);
    let d=length(q);
    let blur=clamp(.65/(v.size.x*size.y),.07,.47);
    if(d>1.+blur){discard;}
    let normal=q/max(.001,d);
    let slope=q*inverseSqrt(max(.16,1.-.85*d*d));
    let bend=v.size.x*size.y/size*(slope*(1.8+.55*seed)+.15*warp);
    let bg=filtered(rendered(uv-bend));
    let rim=smoothstep(.55,.96,d);
    let sky=dot(normal,v.key);
    let spec=q-v.key*(.52+.22*seed);
    let glint=exp(-72.*dot(spec,spec));
    let arc=exp(-abs(d-.83)*11.)*smoothstep(.2,.98,sky);
    let caustic=exp(-10.*abs(d-.61))*smoothstep(.05,.92,-sky);
    let reflection=sqrt(skylight(f.eye.y)*vec3f(.77,.93,1.1));
    let color=bg*(.96-.45*rim-.18*saturate(sky))
        +reflection*(.57*glint+.29*arc+.34*caustic+.04*d);
    let alpha=(1.-smoothstep(.91-blur,1.+blur,d))*fade*.92;
    return vec4f(color*alpha*vignette(uv),alpha);
}
