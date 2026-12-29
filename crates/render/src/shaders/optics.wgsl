@group(0) @binding(15) var hdr: texture_2d<f32>;
@group(0) @binding(16) var bloom: texture_2d<f32>;
@group(0) @binding(45) var<storage,read_write> meter_state:vec4f;
@group(0) @binding(46) var<uniform> camera_exposure:vec4f;
var<workgroup> histogram:array<atomic<u32>,96>;

@compute @workgroup_size(128)
fn meter(@builtin(local_invocation_index) lane:u32){
    for(var i=lane;i<2048u;i+=128u){
        let uv=(vec2f(vec2u(i%64u,i/64u))+.5)/vec2f(64.,32.);
        let pixel=vec2i(uv*vec2f(f.right.w,f.up.w));
        let rgb=textureLoad(hdr,pixel,0).rgb;
        let lum=dot(rgb,vec3f(.2126,.7152,.0722));
        if(lum>=0. && lum<=65504.){
            let sky=textureLoad(motion,pixel,0).x==0.;
            let delta=uv-vec2f(.5,.55);
            let weight=256./(1.+7.*dot(delta,delta))*select(1.,.2,sky);
            let bin=u32(clamp(4.*(log2(max(lum,exp2(-18.)))+18.),0.,95.));
            atomicAdd(&histogram[bin],u32(round(weight)));
        }
    }
    workgroupBarrier();
    if(lane!=0u){return;}
    var total=0.;
    for(var i=0u;i<96u;i++){total+=f32(atomicLoad(&histogram[i]));}
    var sum=0.;
    var start=0.;
    for(var i=0u;i<96u;i++){
        let end=start+f32(atomicLoad(&histogram[i]));
        let count=max(0.,min(end,.78*total)-max(start,.08*total));
        sum+=count*(-18.+(f32(i)+.5)*.25);
        start=end;
    }
    let average=sum/max(1.,.70*total);
    let goal=clamp((log2(.085)-average)*.52,-.56,1.25-.94*f.light.w);
    let elapsed=clamp(f.eye.w-meter_state.y,0.,.25);
    let change=(goal-meter_state.x)*(1.-exp(-elapsed*4.));
    let adapted=meter_state.x+clamp(change,-3.1*elapsed,1.7*elapsed);
    let cut=f.temporal.x==0. || f.focus>0. || meter_state.z==0.;
    meter_state=vec4f(select(adapted,goal,cut),f.eye.w,1.,0.);
}

// Dynamic resolution renders into the top left of each full size target.
fn rendered(uv:vec2f)->vec2f {
    let size=vec2f(textureDimensions(hdr));
    let area=vec2f(f.right.w,f.up.w);
    return clamp(uv*area,vec2f(.5),area-.5)/size;
}

fn filtered(uv:vec2f)->vec3f {
    return textureSampleLevel(hdr,linear_repeat,uv,0.).rgb;
}

fn highlight(uv:vec2f)->vec3f {
    let rgb=filtered(rendered(uv));
    let peak=max(rgb.r,max(rgb.g,rgb.b));
    let threshold=.95;
    let knee=.5;
    let soft=clamp(peak-threshold+knee,0.,2.*knee);
    let excess=max(peak-threshold,soft*soft/(4.*knee));
    return rgb*(excess/max(peak,.0001));
}

@fragment fn highlights(v:Ray)->@location(0) vec4f {
    let size=vec2f(f.right.w,f.up.w);
    let uv=v.pos.xy/ceil(vec2f(textureDimensions(hdr))*.25);
    let a=vec2f(1.,1.)/size;
    let b=vec2f(1.,-1.)/size;
    let light=highlight(uv+a)+highlight(uv-a)+highlight(uv+b)+highlight(uv-b);
    return vec4f(.25*light,1.);
}

@fragment fn diffusion(v:Ray)->@location(0) vec4f {
    let size=vec2f(textureDimensions(hdr));
    let uv=v.pos.xy/max(vec2f(1.),floor(size*.5));
    let x=vec2f(1.75/size.x,0.);
    let y=vec2f(0.,1.75/size.y);
    let axial=filtered(uv+x)+filtered(uv-x)+filtered(uv+y)+filtered(uv-y);
    let diagonal=filtered(uv+x+y)+filtered(uv+x-y)+filtered(uv-x+y)+filtered(uv-x-y);
    return vec4f(.25*filtered(uv)+.125*axial+.0625*diagonal,1.);
}

fn scatter(uv:vec2f,level:f32)->vec3f {
    return textureSampleLevel(bloom,linear_repeat,uv,level).rgb;
}

override extended_range:bool=false;

fn display_range(rgb:vec3f)->vec3f {
    return clamp(rgb,vec3f(0.),vec3f(select(1.,1.825,extended_range)));
}

fn filmic(radiance:vec3f)->vec3f {
    let x=max(vec3f(0.),radiance);
    return x*(x+.068)/(x*(x+.269)+.18);
}

fn grade(rgb:vec3f)->vec3f {
    let luma=dot(rgb,vec3f(.2126,.7152,.0722));
    let saturation=mix(1.065,.98,smoothstep(.36,.95,luma));
    let cool=vec3f(-.082,.04,.082);
    let gold=vec3f(.215,.016,-.19);
    let balance=mix(cool,gold,smoothstep(.15,.62,luma));
    let split=mix(vec3f(luma),rgb,saturation)+balance*luma*(1.-luma);
    return saturate(split)+vec3f(.002,.003,.005)*(1.-smoothstep(0.,.16,luma));
}

fn to_srgb(rgb:vec3f)->vec3f {
    return select(12.92*rgb,1.055*pow(rgb,vec3f(1./2.4))-.055,rgb>vec3f(.0031308));
}

fn defocus(depth:f32)->f32 {
    let z=abs(depth);
    return select(saturate((abs(z-f.focus)-5.)/max(.1,z)),1.,z==0.);
}

fn bokeh(rgb:vec3f,point:vec2f,size:vec2f)->vec3f {
    let radius=defocus(foreground_depth(vec2i(point)))*f.blur*.00012*size.y;
    if(radius<.5){return rgb;}
    let angle=6.2831853*hash(point+f.sweep*113.);
    var axis=vec2f(cos(angle),sin(angle));
    var color=rgb;
    var weight=1.;
    for(var i=0;i<24;i++){
        let disk=axis*sqrt((f32(i)+.5)/24.);
        let tap=clamp(point+radius*disk,vec2f(.5),size-.5);
        let other=defocus(textureLoad(motion,vec2i(tap),0).x);
        let contribution=smoothstep(0.,.12,other);
        color+=contribution*textureLoad(hdr,vec2i(tap),0).rgb;
        weight+=contribution;
        axis=vec2f(-.737369*axis.x-.67549*axis.y,.67549*axis.x-.737369*axis.y);
    }
    return color/weight;
}

@fragment fn develop(v:Ray)->@location(0) vec4f {
    let size=vec2f(f.right.w,f.up.w);
    let uv=v.pos.xy/size;
    let sample=textureLoad(hdr,vec2i(v.pos.xy),0);
    var rgb=sample.rgb;
    if(sample.a>.001) {
        let flow=v.pos.xy/(.009*size.y)+vec2f(f.eye.w*3.,-f.eye.w*14.);
        let warp=vec2f(noise(flow),noise(flow*.67+51.))-.5;
        let shimmer=vec2f(noise(flow*2.48),noise(flow.yx*2.04))-.5;
        let offset=(warp+.51*shimmer)*sample.a*.0075*size.y/size;
        rgb=filtered(rendered(uv+offset));
    }
    if(f.blur>0.){rgb=bokeh(rgb,v.pos.xy,size);}
    let inset=.5/vec2f(textureDimensions(bloom));
    let glow=scatter(clamp(uv,inset,1.-inset),0.)+.18*scatter(uv,1.)+.14*scatter(uv,2.)+.15*scatter(uv,3.)+.16*scatter(uv,4.);
    rgb+=glow*select(1.,f.bloom_strength*.01,f.focus>0.);
    let exposed=rgb*(1.22*exp2(f.exposure+camera_exposure.x));
    var graded=grade(filmic(exposed));
    if(extended_range){
        let peak=max(exposed.r,max(exposed.g,exposed.b));
        let excess=max(peak-1.,0.);
        graded*=1.+3.*excess/(excess+6.);
    }
    var color=to_srgb(graded);
    if(f.focus>0.){
        let balance=vec3f(.14,.018,-.19)*f.warmth*.01;
        color+=balance*(4.*color*max(vec3f(0.),1.-color));
        let luma=dot(color,vec3f(.2126,.7152,.0722));
        color=mix(vec3f(luma),color,f.saturation*.01);
        color=display_range((color-.5)*(f.contrast*.01)+.5);
    }
    let dither=(hash(floor(v.pos.xy))-.5)/255.;
    return vec4f(color+dither,saturate(2.*sample.a));
}

@group(0) @binding(17) var motion: texture_multisampled_2d<f32>;
@group(0) @binding(18) var history: texture_2d<f32>;

struct Resolved {
    @location(0) display: vec4f,
    @location(1) previous: vec4f
}

fn ycocg(c:vec3f)->vec3f{
    return vec3f(dot(c,vec3f(.25,.5,.25)),.5*(c.r-c.b),.5*c.g-.25*(c.r+c.b));
}

fn rgb_from_ycocg(c:vec3f)->vec3f{
    return vec3f(c.x+c.y-c.z,c.x+c.z,c.x-c.y-c.z);
}

fn foreground_depth(px:vec2i)->f32{
    var nearest=textureLoad(motion,px,0).x;
    for(var i=1u;i<textureNumSamples(motion);i++){
        let sample=textureLoad(motion,px,i32(i)).x;
        if(nearest==0. || (sample!=0. && abs(sample)<abs(nearest))){nearest=sample;}
    }
    return nearest;
}

fn reconstruction_weights(shift:f32)->vec3f{
    let offset=vec3f(-1.,0.,1.)+shift;
    let weights=exp2(-4.25*offset*offset);
    return weights/dot(weights,vec3f(1.));
}

fn vignette(uv:vec2f)->f32{
    let edge=2.*uv-1.;
    return 1.-select(.13,f.vignette*.01,f.focus>0.)*smoothstep(.1,1.92,dot(edge,edge));
}

fn print_color(rgb:vec3f,point:vec2f)->vec4f{
    var color=rgb;
    if(f.grain>0.){
        let grain=hash(floor(point))+hash(floor(point)+37.1)-1.;
        color+=grain*f.grain*.0016;
    }
    return vec4f(color,1.);
}

// A Catmull-Rom history filter in five bilinear taps. Plain bilinear sampling
// loses detail every frame the camera moves.
fn previous_color(uv:vec2f,size:vec2f)->vec3f{
    let p=uv*size;
    let center=floor(p-.5)+.5;
    let t=p-center;
    let a=t*(-.5+t*(1.-.5*t));
    let b=1.+t*t*(-2.5+1.5*t);
    let c=t*(.5+t*(2.-1.5*t));
    let e=t*t*(-.5+.5*t);
    let mid=b+c;
    let lo=(center-1.)/size;
    let at=(center+c/mid)/size;
    let hi=(center+2.)/size;
    let sum=vec4f(filtered_history(vec2f(at.x,lo.y)),1.)*mid.x*a.y
        +vec4f(filtered_history(vec2f(lo.x,at.y)),1.)*a.x*mid.y
        +vec4f(filtered_history(at),1.)*mid.x*mid.y
        +vec4f(filtered_history(vec2f(hi.x,at.y)),1.)*e.x*mid.y
        +vec4f(filtered_history(vec2f(at.x,hi.y)),1.)*mid.x*e.y;
    return max(vec3f(0.),sum.rgb/sum.a);
}
fn filtered_history(uv:vec2f)->vec3f{
    return textureSampleLevel(history,linear_repeat,uv,0.).rgb;
}

@fragment fn temporal(v:Ray)->Resolved{
    let size=vec2f(textureDimensions(hdr));
    let area=vec2f(f.right.w,f.up.w);
    let scale=area/size;
    let jitter=f.temporal.yz*area*vec2f(.5,-.5);
    let at=v.pos.xy*scale;
    let px=clamp(vec2i(floor(at-jitter)),vec2i(0),vec2i(area)-1);
    let shift=vec2f(px)+.5+jitter-at;
    let fresh=textureLoad(hdr,px,0);
    let depth=foreground_depth(px);
    let white=min(min(fresh.r,fresh.g),fresh.b);
    let solar=smoothstep(.995,.9995,dot(normalize(v.direction),f.solar.xyz));
    let lens=mix(vignette(v.pos.xy/size),1.,solar*smoothstep(.87,.985,white));
    let wx=reconstruction_weights(shift.x);
    let wy=reconstruction_weights(shift.y);
    var centered=vec3f(0.);
    var sum=vec3f(0.);
    var square=vec3f(0.);
    for(var y=-1;y<=1;y++){
        for(var x=-1;x<=1;x++){
            let q=clamp(px+vec2i(x,y),vec2i(0),vec2i(area)-1);
            let tap=ycocg(textureLoad(hdr,q,0).rgb);
            centered+=tap*wx[x+1]*wy[y+1];
            sum+=tap;
            square+=tap*tap;
        }
    }
    if(f.temporal.x==0.){
        let rgb=display_range(rgb_from_ycocg(centered));
        return Resolved(print_color(rgb*lens,v.pos.xy),vec4f(rgb,depth));
    }
    let mean=sum/9.;
    let sigma=sqrt(max(square/9.-mean*mean,vec3f(0.)));
    let ray=v.direction-f.right.xyz*f.temporal.y-f.up.xyz*f.temporal.z;
    var prev=f.previous_world*vec4f(ray,0.);
    if(depth>0.){prev=f.previous_world*vec4f(ray*depth,1.);}
    if(depth<0.){prev=f.previous_subject*vec4f(ray*(-depth),1.);}
    let uv=vec2f(.5,-.5)*prev.xy/max(.0001,prev.w)+.5;
    var result=centered;
    if(prev.w>0. && all(uv>vec2f(0.)) && all(uv<vec2f(1.))){
        let old_depth=textureLoad(history,vec2i(uv*size),0).a;
        let same_depth=depth==0. || abs(abs(old_depth)-prev.w)<max(.5,.045*prev.w);
        if(same_depth && sign(old_depth)==sign(depth)){
            let old=ycocg(previous_color(uv,size));
            let range=1.32*sigma+vec3f(.004,.002,.002);
            let delta=old-mean;
            let outside=abs(delta)/max(abs(centered-mean),range);
            let clipped=mean+delta/max(1.,max(outside.x,max(outside.y,outside.z)));
            let speed=length(uv*size-v.pos.xy);
            let difference=abs(centered-old);
            let response=smoothstep(.045,.32,max(difference.x,.6*max(difference.y,difference.z)));
            let stability=mix(.89,.52,smoothstep(.5,18.,speed))*(1.-.84*smoothstep(28.,94.,speed));
            // Trust a new sample less when it lands far from this output pixel.
            let offset=shift/scale;
            let near=mix(1.,max(.4,exp2(-2.2*dot(offset,offset))),saturate(4.-4.*scale.x));
            let sky_pixel=depth==0.;
            let steady=select(1.-(1.-stability)*near,.46,sky_pixel);
            let weight=steady*(1.-.63*response)*(1.-fresh.a);
            let current=mix(centered,ycocg(fresh.rgb),select(weight*.82,0.,sky_pixel));
            result=mix(current,clipped,weight);
        }
    }
    let color=display_range(rgb_from_ycocg(result));
    let contrast=smoothstep(.006,.063,sigma.x)*(1.-.51*smoothstep(.085,.27,sigma.x));
    let detail=clamp(result.x-mean.x,-.083,.083)*contrast*(.46+.48*(1.-scale.x));
    var display=display_range(color+detail);
    let velocity=uv*size-v.pos.xy;
    let speed=length(velocity);
    if(f.focus==0. && prev.w>0. && speed>2. && speed<.3*size.x){
        let stride=velocity*min(.088,2.25/speed)*scale;
        var sum_color=display;
        var weight=1.;
        for(var i=-2;i<=2;i++){
            if(i==0){continue;}
            let q=clamp(vec2i(at-jitter+f32(i)*stride),vec2i(0),vec2i(area)-1);
            let z=textureLoad(motion,q,0).x;
            if(sign(z)==sign(depth) && abs(z-depth)<=max(.15,.12*abs(depth))){
                sum_color+=textureLoad(hdr,q,0).rgb;
                weight+=1.;
            }
        }
        display=mix(display,sum_color/weight,.72*smoothstep(2.,11.,speed));
    }
    return Resolved(print_color(display*lens,v.pos.xy),vec4f(color,depth));
}
