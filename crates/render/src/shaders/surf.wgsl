struct Breaker {
    phase:f32,
    energy:f32,
    height:f32,
    tilt:f32,
}

fn breaker_share(d:f32)->f32 {
    return 1.-smoothstep(14.,82.,d);
}

fn shore_wave(p:vec2f,d:f32,depth:f32)->Breaker {
    let q=p*(6.2831853/period);
    let time=f.eye.w;
    let bend=sin(dot(q,vec2f(18.,31.)))+.62*sin(dot(q,vec2f(-46.,26.)));
    let cross_sea=sin(dot(q,vec2f(-57.,119.))+.37*time+.056*d);
    let group=.82+.2*sin(.24*time+dot(q,vec2f(32.,-53.)))+.16*cross_sea;
    let wind=smoothstep(4.,21.,f.storm.y);
    let stretch=1.+.006*max(0.,d);
    let phase=-f.swell[5].w+bend+.53*cross_sea+.234*d/stretch;
    let turn=phase+.32*sin(phase)+.28*(cos(phase)-1.);
    let runup=(.46+.52*wind)*group*(.08+.92*pow(saturate(.5+.5*cos(phase-.64)),1.5));
    let incoming=(.78+.72*wind)*group;
    let amp=min(incoming,.32*max(0.,depth)+.08);
    let crest=amp*(cos(turn)+.28*cos(2.*turn));
    let front=smoothstep(0.,11.,d);
    let height=mix(runup,crest,front)*smoothstep(-14.,-1.,d);
    let steep=.234*(1.+.32*cos(phase)-.28*sin(phase))/(stretch*stretch);
    let tilt=amp*(sin(turn)+.56*sin(2.*turn))*steep*front;
    let spill=smoothstep(.105,.32,incoming/max(.4,depth));
    return Breaker(phase,spill*group,height,tilt);
}

fn whitewater(p:vec2f,d:f32,wave:Breaker,pixel:f32,normal:vec2f)->f32 {
    let tide=f.eye.w;
    let q=p+normal*(1.25*sin(wave.phase-.45))+vec2f(.23,-.37)*tide;
    let detail=1.-smoothstep(.4,3.4,pixel);
    let pockets=sea_noise(q,vec2f(639.));
    let eddies=sea_noise(q,vec2f(4260.));
    var flecks=eddies;
    if(detail>0.){
        flecks=mix(eddies,sea_noise(q.yx+eddies*.95,vec2f(24740.)),.56*detail);
    }
    let ragged=(eddies-.5)*.68+(flecks-.5)*.37+(pockets-.5)*.54;
    let curl=wave.phase+ragged;
    let lip=smoothstep(.81,.992,cos(curl+.12));
    let tail=smoothstep(-.33,.94,cos(curl-1.16));
    let broken=smoothstep(.13,.78,wave.energy+.56*(pockets-.5));
    let wake=tail*smoothstep(.19,.76,flecks+.32*(eddies-.5));
    let breaking=broken*(lip*(.68+.38*flecks)+.64*wake);
    let wash=smoothstep(.035,.48,wave.height+.21*ragged)*(.12+.54*flecks);
    var foam=mix(wash,breaking,smoothstep(-2.,6.,d));
    if(pixel<.68 && foam>0.){
        let swirl=q+vec2f(eddies,flecks)*.84;
        let grain=sea_noise(swirl,vec2f(70211.));
        let lace=sea_noise(swirl.yx+.11*grain+.063*tide,vec2f(112873.));
        let bubbles=1.-abs(grain-lace)*1.52;
        let holes=smoothstep(.22,.66,.52*grain+.48*lace+.43*(flecks-.5));
        let froth=foam*(.18+1.12*holes+.45*bubbles);
        foam=mix(foam,froth,1.-smoothstep(.055,.68,pixel));
        if(pixel<.16){
            let spray=sea_noise(swirl+.067*lace,vec2f(348169.));
            foam*=1.+1.08*(spray-.5)*(1.-smoothstep(.015,.16,pixel));
        }
    }
    let coverage=foam*inverseSqrt(1.+foam*foam);
    return saturate(mix(coverage,.15*wave.energy,smoothstep(2.,9.,pixel)));
}

fn surf_light(light:f32)->vec3f{
    return vec3f(.78,.95,1.06)*.37*skylight(0.)+vec3f(.85,.82,.72)*light*f.light.rgb;
}

fn shore_normal(uv:vec2f)->vec2f{
    let offset=vec2f(5./period,0.);
    let next=vec2f(textureSampleLevel(relief,linear_repeat,uv+offset,0.).b,
                   textureSampleLevel(relief,linear_repeat,uv+offset.yx,0.).b);
    let prev=vec2f(textureSampleLevel(relief,linear_repeat,uv-offset,0.).b,
                   textureSampleLevel(relief,linear_repeat,uv-offset.yx,0.).b);
    return clamp((next-prev)*25.5,vec2f(-1.),vec2f(1.));
}

struct Swell {
    height:f32,
    state:vec3f,
}

fn sea_ridge(roll:vec2f,number:f32,depth:f32)->vec2f{
    let tall=length(roll);
    if(tall<.00001){return vec2f(roll.x,1.);}
    let x=clamp(number*depth,.05,5.);
    let s=sinh(x);
    let c=cosh(x);
    let u=.25*number*tall*c*(1.+2.*c*c)/(s*s*s);
    let narrow=min(36.,1.+u*(10.3-6.3/(1.+4.*u)));
    let amplitude=min(tall*(1.+.3*smoothstep(2.,20.,narrow)),.6*depth);
    let up=tall+roll.x;
    let width=up+narrow*(tall-roll.x);
    let height=2.*amplitude*(up/width-1./(1.+sqrt(narrow)));
    return vec2f(height,4.*amplitude*tall*narrow/(width*width));
}

fn swell_surface(p:vec2f)->Swell{
    let range=length(vec3f(p.x,0.,p.y)-f.eye.xyz);
    let fade=1.-smoothstep(830.,1400.,range);
    if(fade<=0.){return Swell();}
    let bed=textureSampleLevel(relief,linear_repeat,p/period+.50048828125,0.);
    let drop=subsidence(p);
    let depth=bed.r*127.5-24.+drop;
    let d=bed.b*255.-96.+2.*drop;
    let share=breaker_share(d);
    var breaker=0.;
    if(share>0. && d> -14.){
        let wave=shore_wave(p,d,depth);
        breaker=wave.height*(1.-smoothstep(135.,380.,range));
    }
    if(depth<=0. || share>=1.){return Swell(breaker*share,vec3f(0.));}
    let gain=fade*smoothstep(0.,5.,depth);
    var roll=vec2f(0.);
    var bend=vec2f(0.,.000001);
    var tilt=vec2f(0.);
    var height=0.;
    var slope=vec2f(0.);
    var packed=0.;
    let spacing=1.+max(0.,range-48.)*.035;
    for(var i=0u;i<32u;i++){
        let wave=f.swell[i];
        let k=length(wave.xy);
        let a=wave.z*gain*(1.-smoothstep(1.15,2.65,spacing*k));
        if(a<=0.){continue;}
        let turn=dot(wave.xy,p)+wave.w;
        let c=cos(turn);
        let s=sin(turn);
        if(k<.16){
            roll+=a*vec2f(c,s);
            bend+=a*vec2f(k,1.);
            tilt+=wave.xy*(a*s);
        }else{
            let sharp=min(.22,1.1*k*a);
            height+=a*(c+sharp*(2.*c*c-1.));
            slope+=wave.xy*(a*s*(1.+4.*sharp*c));
        }
        packed+=k*a*c;
    }
    let ridge=sea_ridge(roll,bend.x/bend.y,depth);
    height+=ridge.x;
    slope+=tilt*ridge.y;
    let wind=smoothstep(5.,21.,f.storm.y);
    let froth=smoothstep(.20-.07*wind,.33-.07*wind,packed);
    let spill=smoothstep(.18,.36,height/max(.1,depth));
    return Swell(mix(max(height,-.7*depth),breaker,share),vec3f(slope,max(froth,spill))*(1.-share));
}
