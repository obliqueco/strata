// Independent, directionally spread gravity wave spectra. Each channel pair
// stores a surface gradient. Angular frequency follows omega² = g |k|.
var<workgroup> wave_vectors:array<vec4f,24>;
var<workgroup> wave_parameters:array<vec4f,24>;

@compute @workgroup_size(16,16)
fn waves(@builtin(global_invocation_id) id:vec3u,@builtin(local_invocation_index) lane:u32){
    if(lane<24u){
        let i=f32(lane);
        let a=i*2.39996;
        let k=round(vec2f(cos(a)*.72,sin(a))*(6.+f32(i)*1.93));
        let l=round(vec2f(sin(a+.73),cos(a+.73)*.64)*(9.+f32(i)*2.8));
        let freq=vec2f(length(k),length(l));
        let phase=a*vec2f(5.7,1.37)-sqrt(61.638*freq/vec2f(839.,119.))*f.eye.w;
        wave_vectors[lane]=vec4f(k,l);
        wave_parameters[lane]=vec4f(phase,vec2f(.054,.056)/freq);
    }
    workgroupBarrier();
    let p=vec2f(id.xy)*(6.283185/256.);
    var slopes=vec4f(0.);
    for(var i=0u;i<24u;i++){
        let v=wave_vectors[i];
        let params=wave_parameters[i];
        let amplitude=cos(vec2f(dot(v.xy,p),dot(v.zw,p))+params.xy)*params.zw;
        slopes+=v*amplitude.xxyy;
    }
    textureStore(wave_out,id.xy,slopes);
}

fn sea_noise(p:vec2f,cells:vec2f)->f32{
    let q=p*(cells/period);
    let lo=floor(q)-floor(p/period)*cells;
    let hi=select(lo+1.,vec2f(0.),lo+1.>=cells);
    let u=smoothstep(vec2f(0.),vec2f(1.),fract(q));
    return mix(mix(hash(lo),hash(vec2f(hi.x,lo.y)),u.x),mix(hash(vec2f(lo.x,hi.y)),hash(hi),u.x),u.y);
}
fn foam_noise(p:vec2f)->f32{
    return .55*sea_noise(p,vec2f(20480.))+.3*sea_noise(p,vec2f(43622.))+.15*sea_noise(p,vec2f(90112.));
}
fn wave_sample(p:vec2f,cycles:f32,lod:f32)->vec4f{
    return textureSampleLevel(ocean,linear_repeat,p*(cycles/period),lod+log2(cycles/period));
}
fn sea_color(d:vec3f,dist:f32,water_point:vec3f,state:vec3f)->vec3f{
    let p=water_point.xz;
    let sunlight_here=direct_light(water_point);
    let shade_mask=water_shadow(water_point);
    let light=sunlight_here*shade_mask;
    let pixel=dist*2.*length(f.up.xyz)/f.up.w;
    let coast_uv=p/period+.50048828125;
    let bed_info=textureSampleLevel(relief,linear_repeat,coast_uv,0.);
    let fade=tile_fade(p);
    let drop=subsidence(p);
    let bed_depth=mix(bed_info.r*127.5-24.+drop,103.5,fade);
    let depth=bed_depth+water_point.y;
    let shore=bed_info.b*255.-96.+drop*2.;
    let offshore=max(0.,shore);
    let incidence_y=abs(d.y+dot(d.xz,state.xy));
    let footprint=pixel/max(.001,max(abs(d.y),incidence_y));
    let lod=log2(max(.001,footprint)*256.);
    let broad=(1.-smoothstep(4000.,12000.,dist))*(1.-smoothstep(12.,76.,footprint));
    let resolved=(1.-smoothstep(590.,4500.,dist))*(1.-smoothstep(.41,4.6,footprint));
    let fine=(1.-smoothstep(320.,1700.,dist))*(1.-smoothstep(.18,1.45,footprint));
    var warp=vec2f(0.);
    var w=vec2f(0.);
    var c=vec2f(0.);
    let rain=rain_field(p-f.drift);
    var slope=state.xy+ripples(p,footprint,rain)*.5;
    let sea=mix(smoothstep(6.,22.,f.storm.y),rain,f.front.x);
    if(broad>0.){
        warp=vec2f(sea_noise(p,vec2f(191.)),sea_noise(p.yx,vec2f(140.)))-.5;
        let centre=p+warp*24.;
        let spread=.25*max(0.,footprint-pixel)*d.xz;
        let band_lod=log2(max(.001,max(pixel,.5*footprint))*256.);
        w=.5*(wave_sample(centre-spread,20.,band_lod).xy+wave_sample(centre+spread,20.,band_lod).xy);
        slope+=w*(.223+.14*sea)*broad;
    }
    let q=p+warp*17.+w*3.;
    let distant=smoothstep(3.,24.,footprint)*(1.-smoothstep(75.,350.,footprint));
    let streak_weight=smoothstep(220.,950.,dist)*(1.-smoothstep(15.,100.,footprint));
    var bands=0.;
    if(streak_weight>0. || distant>0.){
        let drift=p-f.front.zw*f.eye.w*.23+warp*29.;
        let wind_uv=vec2f(drift.x-.25*drift.y,drift.y+.25*drift.x);
        let swath=sea_noise(wind_uv,vec2f(116.,28.))-.5;
        let ribbon=sea_noise(wind_uv,vec2f(408.,60.))-.5;
        bands=streak_weight*mix(ribbon,swath,smoothstep(8.,48.,footprint));
        let chop=sea_noise(wind_uv.yx,vec2f(92.,216.))-.5;
        slope+=vec2f(swath,chop)*distant*(.055+.038*sea);
    }
    let gust=.65+.64*smoothstep(-.47,.48,warp.x-.57*warp.y)+.42*bands;
    if(resolved>0.){
        c=wave_sample(q,138.,lod-.55).zw;
        slope+=c*(.245+.12*sea)*resolved*gust;
    }
    if(fine>0.){
        let rot=mat2x2f(.8,.6,-.6,.8);
        let micro=transpose(rot)*wave_sample(rot*(q+w*3.),515.,lod-.5).zw;
        slope+=micro*.21*fine*gust;
        if(footprint<.29){
            let drift=vec2f(-.26,.18)*f.eye.w;
            let capillary=wave_sample(q+c*.31+drift,1689.,lod).zw;
            slope+=capillary*(.12+.08*sea)*gust*fine*(1.-smoothstep(.035,.29,footprint));
            if(footprint<.045){
                let ripple=rot*(p+drift*.53+capillary*.046);
                let grain=wave_sample(ripple,6185.,lod).zw;
                slope+=transpose(rot)*grain*(.047+.03*sea)*gust*(1.-smoothstep(.005,.045,footprint));
            }
        }
    }
    var foam_cover=0.;
    var crest_light=.44*smoothstep(.14,1.2,water_point.y)*saturate(.5+dot(d,f.key.xyz));
    let surf=breaker_share(shore)*smoothstep(-14.,-1.,shore)*(1.-fade);
    if(surf>0.){
        let wave=shore_wave(p,shore,bed_depth);
        let normal=shore_normal(coast_uv);
        slope*=1.-.54*surf*(1.-smoothstep(0.,2.,depth));
        slope+=normal*wave.tilt*surf*(1.-smoothstep(3.,14.,footprint));
        foam_cover=whitewater(p,shore,wave,footprint,normal)*surf*(.58+.42*bed_info.a);
        crest_light+=surf*smoothstep(.06,1.1,wave.height);
    }
    if((f.epic>0. || fine>0.) && resolved>0.){
        let crosswind=vec2f(-.72,.69);
        let phase=dot(q,vec2f(-1070.,1026.)*(6.2831853/period))-f.eye.w*2.36+warp.y*7.+w.y*6.;
        let breaker=sin(phase)+.32*sin(phase*2.);
        let energy=gust*resolved*max(f.epic,fine)*smoothstep(0.,7.,depth);
        slope+=crosswind*(.027+.04*sea)*breaker*energy;
        let steep=smoothstep(.14,.32,dot(w+c,crosswind))*smoothstep(.68,1.,cos(phase));
        crest_light+=steep*energy*(.23+.41*sea);
        let peak=mix(smoothstep(.12,.85,water_point.y),1.,smoothstep(230.,650.,dist));
        if(steep*peak>0.){
            foam_cover=max(foam_cover,steep*energy*peak*(.047+.53*sea)*smoothstep(.32,.68,foam_noise(q)));
        }
    }
    let n=normalize(vec3f(slope.x,1.,slope.y));
    let r=reflect(d,n);
    let incidence=saturate(dot(-d,n));
    let unresolved=smoothstep(.4,16.,footprint);
    let average_incidence=sqrt(incidence*incidence+unresolved*(.012+.014*sea)*(.95+.8*bands));
    let fresnel=.0204+.9796*pow(1.-saturate(average_incidence),5.)*(1.-.14*sea);
    let variance=(1.-fine*fine)*.36+(1.-resolved*resolved)*.64;
    let rough_sea=variance*gust*(.75+.5*sea);
    let reflected=planar_reflection(d,r,footprint,depth,dist,rough_sea);
    let subject=saturate(-reflected.a);
    var patches=.5;
    if(broad>0.){
        let uv=p+warp*90.;
        patches+=broad*(.68*sea_noise(uv,vec2f(33.))+.32*sea_noise(uv,vec2f(84.))-.5);
    }
    let deep=mix(mix(vec3f(.002,.024,.056),vec3f(.005,.076,.108),patches),vec3f(.013,.041,.054),.74*gloom(0.));
    let thickness_m=max(0.,depth);
    let shelf=exp(-thickness_m*.091);
    var water=deep*(1.+.32*bands)+vec3f(.008,.157,.112)*shelf;
    water+=vec3f(.033,.181,.159)*crest_light;
    let horizon=pow(saturate(dot(d,f.key.xyz)),4.);
    let crest=saturate(8.*dot(-slope,f.key.xz))*saturate(1.+d.y);
    water+=vec3f(.007,.088,.073)*crest*(.24+.76*horizon)*sunlight_here;
    if(depth<35. && dist<5100.){
        let ray=refract(d,n,.7502);
        let path=thickness_m/max(.42,-ray.y);
        let bed_uv=p+ray.xz*path;
        let floor_mat=material(bed_uv*(309./period),6,log2(max(1.,footprint*19.3)));
        let caustic=wave_sample(bed_uv+c*1.4,269.,lod).zw;
        let filaments=min(abs(caustic.x+.065),abs(caustic.y-.04));
        let focus=(1.-smoothstep(.008,.057,filaments))*resolved*light*smoothstep(.1,1.2,path);
        let bed=floor_mat.base*(floor_mat.arm.r+.18*floor_mat.normal.y);
        var bottom=mix(bed*vec3f(1.24,1.32,1.41),vec3f(.46,.39,.265),.54*bed_info.a)*(.84+.76*focus);
        if(f.epic>0.){
            let reef=textureSampleLevel(maps,linear_repeat,bed_uv*(195./period),19,log2(max(1.,footprint*12.2))).rgb;
            let pools=smoothstep(.39,.7,sea_noise(bed_uv,vec2f(443.))+.32*(reef.b-.5))*(1.-.68*bed_info.a);
            let kelp=vec3f(.032,.074,.035)*(.36+1.7*reef.b);
            bottom=mix(bottom*(.57+.86*reef.b),kelp,pools);
            let rays=wave_sample(bed_uv.yx+1.8*w,431.,lod).zw;
            let network=1.-smoothstep(.007,.046,abs(rays.x+caustic.y));
            bottom*=1.+(network+.42*focus)*resolved*light*smoothstep(.12,1.8,path);
        }
        let transmission=exp(-vec3f(.38,.136,.107)*path)*(1.-smoothstep(24.,35.,depth))*(1.-smoothstep(2300.,5100.,dist));
        water=mix(water,bottom,transmission);
    }
    let shadow=(1.-shade_mask)*sunlight_here;
    let scatter=water*(.31*skylight(0.)+.69*light*f.light.rgb)*(1.-.46*subject);
    let sky_filter=mix(vec3f(1.),vec3f(.68,.79,.9),unresolved);
    let sky_visibility=.14+.86*smoothstep(-.22,.07,r.y);
    var col=mix(scatter,reflected.rgb*sky_filter,fresnel*sky_visibility)*(1.-.42*shadow);
    let shine=saturate(dot(r,f.key.xyz));
    let spread=1./(1.+min(18.,6.*footprint)+12.*rough_sea+1.8*sea);
    col+=local_light(water_point,n)*(.012+.05*water+.5*fresnel);
    let facets=1.+.62*bands+.32*streak_weight*clamp(6.*(w.x-w.y),-1.,1.);
    let glint=.047*pow(shine,57.)+.55*pow(shine,625.)+34.*spread*pow(shine,10240.*spread)*facets;
    col+=vec3f(1.,.89,.74)*f.light.rgb*glint*(1.-abs(reflected.a))*light;
    col=mix(col,surf_light(light),foam_cover);
    if(sea>0. && broad>0. && offshore>40. && dist>230.){
        // Whitecaps ride the steepest crests and drift downwind.
        let q=p+vec2f(3.,-5.)*f.eye.w*.6+w*30.;
        let ridge=1.-abs(2.*sea_noise(q,vec2f(901.,2785.))-1.);
        let group=smoothstep(.5,.78,sea_noise(q+226.,vec2f(508.)));
        let detail=1.-smoothstep(.8,6.,footprint);
        let cap=sea*group*smoothstep(.84,.98,ridge)*broad*detail*smoothstep(230.,650.,dist)*smoothstep(40.,82.,offshore);
        if(cap>.01){
            let froth=smoothstep(.36,.62,foam_noise(q+f.eye.w*.32));
            col=mix(col,surf_light(light)*.8,.7*cap*mix(.3,froth,detail));
        }
    }
    if(state.z>.005){
        let foam_uv=p+1.8*(c+w)+state.xy*.65-f.front.zw*f.eye.w*.03;
        let torn=sea_noise(foam_uv,vec2f(3100.,1570.))-.5;
        let froth=foam_noise(foam_uv+.4*torn+f.eye.w*.13);
        let bubbles=sea_noise(foam_uv-f.eye.w*.209,vec2f(109773.));
        let much=saturate(state.z);
        let uneven=exp(.8*(torn/.33-.4));
        let lace=mix(uneven,1.,much)*much;
        let cover=saturate(lace*(.12+1.2*smoothstep(.36,.7,froth*.63+bubbles*.37+.12*much)));
        let white=vec3f(.84,1.02,1.12)*(.32*skylight(0.)+.75*light*f.light.rgb)*(.6+.7*froth);
        col=mix(col,white,cover);
    }

    col=water_interaction(col,water_point,depth,w,light);
    if(dist>12000.){col=mix(col,distant_sky(d),smoothstep(12000.,far_air,dist));}
    return col;
}
