struct RockLeaf {
    @builtin(position) clip:vec4f,
    @location(0) normal:vec3f,
    @location(1) world:vec3f,
    @location(2) color:vec3f,
    @location(3) @interpolate(flat) radius:f32,
}

@vertex fn rock(@builtin(vertex_index) index:u32,@location(0) root:vec4f)->RockLeaf{
    let origin=scenery_root(root);
    let d=distance(origin,f.eye.xyz)/f.scenery_scale;
    let cell=scenery_grid(index,d);
    let seed=hash(root.xz*.19+vec2f(11.3,5.7));
    let cover=1.-smoothstep(240.,1600.,d);
    let scale=(.72+3.15*hash(root.zx*.41+17.))*growth(root.w,cover);
    let axis=vec3f(1.,.45+.52*seed,.59+.58*hash(root.xz*.53+91.));
    let angle=cell.x+seed*6.2831853;
    let t=cell.y*2.-1.;
    let spoke=vec3f(cos(angle),0.,sin(angle));
    let outline=1.+.12*cos(angle*3.+t+seed*37.)+.074*sin(angle*5.+t*6.);
    let radial=sqrt(max(0.,1.-t*t));
    let offset=spoke*radial*outline+vec3f(.21*t,t*(1.36-.36*t*t),.08*t);
    let point=origin+scale*(axis*offset-vec3f(0.,.16,0.));
    let normal=normalize((spoke*radial+vec3f(0.,t,0.))/axis);
    let shade=mix(vec3f(.133,.119,.092),vec3f(.088,.099,.104),seed)*(.56+.58*smoothstep(-.3,.64,t));
    return RockLeaf(f.vp*vec4f(point,1.),normal,point,shade,0.);
}

fn stone_radius(root:vec4f)->f32{
    let reach=min(400.,root.w*240.)*f.scenery_scale;
    return root.w*(1.-smoothstep(reach*.68,reach,distance(root.xyz,f.eye.xyz)));
}

fn stone_axes(root:vec4f)->vec3f{
    let chunky=smoothstep(.12,1.1,root.w);
    let p=root.xz+f.region;
    let depth=hash(p.yx*.71+17.);
    let height=hash(p*.36+51.);
    return vec3f(1.,.33+.36*height+chunky*.28,.51+.46*depth);
}

fn stone_turn(root:vec4f)->mat2x2f{
    let a=hash((root.xz+f.region)*.19+3.7)*6.2831853;
    return mat2x2f(cos(a),sin(a),-sin(a),cos(a));
}

@vertex fn shore_rock(@builtin(vertex_index) index:u32,@location(0) root:vec4f,@location(1) slope:vec2f)->RockLeaf{
    let d=distance(root.xyz,f.eye.xyz)/(f.scenery_scale*root.w);
    var cell=vec2f(f32(index%32u),f32(index/32u))*.5;
    cell.x-=fract(cell.x)*smoothstep(5.,8.,d);
    cell-=cell%vec2f(2.)*smoothstep(14.,24.,d);
    cell.y-=cell.y%4.*smoothstep(47.,72.,d);
    let a=cell.x*.39269908;
    let lat=(cell.y-8.)*.19634954;
    let radial=max(0.,cos(lat));
    let dir=vec3f(cos(a)*radial,sin(lat),sin(a)*radial);
    let p=root.xz+f.region;
    let seed=hash(p.yx*.29+8.);
    let fracture=hash(p*.67+47.);
    let block=smoothstep(.095,.72,root.w)*(.46+.54*fracture);
    let squared=dir*dir;
    let boxy=inverseSqrt(sqrt(dot(squared,squared)));
    let seam=dot(dir,vec3f(.55,1.,.43-seed));
    let cut=max(.01,max(seam,dot(dir,vec3f(-.91,.58,fracture-.47))));
    let slab=min(boxy,(.78+.32*seed)/cut);
    var chips=.09*sin(a*3.+seed*29.+dir.y)+.055*cos(a*5.+dir.y*4.+seed*17.);
    if(d<14.){
        let chip=noise(dir.xz*8.1+dir.y*3.6+seed*58.)-.5;
        chips+=chip*.095*block*(1.-smoothstep(5.,14.,d));
    }
    let outline=mix(1.,slab,block)*(1.+radial*chips*(.43+.81*block));
    let axes=stone_axes(root);
    let local=axes*(dir*outline+vec3f(.21*dir.y*(fracture-.5),-.17,.12*dir.y));
    let turn=stone_turn(root);
    let offset=turn*local.xz;
    let grade=slope*min(.82,.45/max(.01,length(slope)));
    let point=root.xyz+stone_radius(root)*vec3f(offset.x,local.y+dot(grade,offset),offset.y);
    let up=dir.y/axes.y;
    let n=turn*(dir.xz/axes.xz)-grade*up;
    let normal=normalize(vec3f(n.x,up,n.y));
    let tone=hash(p.yx*.59+29.);
    let granite=mix(vec3f(.081,.086,.091),vec3f(.285,.226,.162),tone);
    let quartz=vec3f(.54,.48,.39)*smoothstep(.88,1.,seed)*(1.-block);
    let shade=(granite*(.56+.69*fracture)+quartz)*(.37+.73*smoothstep(-.1,.62,dir.y));
    return RockLeaf(f.vp*vec4f(point,1.),normal,point,shade,root.w);
}

struct Footprint {
    @builtin(position) clip:vec4f,
    @location(0) local:vec2f,
    @location(1) @interpolate(flat) reach:vec2f,
}

@vertex fn stone_footprint(@builtin(vertex_index) index:u32,@location(0) root:vec4f,@location(1) slope:vec2f)->Footprint{
    let axes=stone_axes(root);
    let turn=stone_turn(root);
    let radius=stone_radius(root);
    let sun=transpose(turn)*f.key.xz;
    let reach=-sun/axes.xz*(axes.y*.71)/max(.38,f.key.y-dot(f.key.xz,slope));
    let corner=vec2f(f32(index%2u),f32(index/2u))*2.-1.;
    let local=corner*(1.55+.5*abs(reach))+.5*reach;
    let offset=turn*(local*axes.xz)*radius;
    let point=root.xyz+vec3f(offset.x,dot(offset,slope)+.009*radius+.002,offset.y);
    return Footprint(f.vp*vec4f(point,1.),local,reach);
}

@fragment fn stone_contact(v:Footprint)->ScenePixel{
    let t=saturate(dot(v.local,v.reach)/max(.001,dot(v.reach,v.reach)));
    let shadow=1.-smoothstep(.55,1.04,length(v.local-v.reach*t)+t*.24);
    let contact=1.-smoothstep(.54,1.53,length(v.local));
    let opacity=.48*contact+.43*shadow*(1.-.8*f.sky.x);
    return ScenePixel(vec4f(0.,0.,0.,opacity),0.);
}

@fragment fn rocks(v:RockLeaf)->ScenePixel{
    let dx=dpdx(v.world);
    let dy=dpdy(v.world);
    let dist=distance(v.world,f.eye.xyz);
    let view=normalize(f.eye.xyz-v.world);
    let face=normalize(cross(dy,dx));
    let sharp=select(.53,mix(.23,1.34,smoothstep(.09,.97,v.radius)),v.radius>0.);
    var normal=normalize(v.normal+sharp*face*sign(dot(face,v.normal)));
    let d=dist/f.scenery_scale;
    let detail=1.-smoothstep(180.,640.,d);
    var color=v.color;
    var rough=.81;
    if(v.radius>0.){
        let projected=d/v.radius;
        let fine=(1.-smoothstep(36.,135.,projected))*(1.-smoothstep(70.,240.,d));
        if(fine>0.){
            let uv=(v.world+vec3f(f.region.x,0.,f.region.y))/3.9;
            let weights=pow(abs(normal),vec3f(4.));
            let blend=weights/dot(weights,vec3f(1.));
            var bump=vec3f(0.);
            var tint=0.;
            var gloss=0.;
            for(var i=0;i<3;i++){
                let w=blend[i];
                if(w<.01){continue;}
                var u=vec3f(1.,0.,0.);
                var b=vec3f(0.,0.,1.);
                if(i==0){u=vec3f(0.,0.,1.);b=vec3f(0.,-1.,0.);}
                if(i==2){b=vec3f(0.,-1.,0.);}
                let coord=vec2f(dot(uv,u),dot(uv,b));
                let du=vec2f(dot(dx,u),dot(dx,b))/3.9;
                let dv=vec2f(dot(dy,u),dot(dy,b))/3.9;
                let stone=ground(coord,0,du,dv);
                var tilt=stone.normal.xy;
                var grain=clamp(dot(stone.base,vec3f(2.45)),.42,1.78)*stone.arm.r;
                if(d<46.){
                    let grit=micro_surface(17,coord*6.,du*6.,dv*6.)*(1.-smoothstep(14.,46.,d));
                    tilt+=.54*grit.xy;
                    grain*=1.+.53*grit.z;
                }
                bump+=w*(tilt.x*u-tilt.y*b);
                tint+=w*grain;
                gloss+=w*stone.arm.g;
            }
            color*=mix(1.,tint,fine);
            normal=normalize(normal+fine*.64*(bump-dot(normal,bump)*normal));
            rough=mix(rough,gloss,fine);
        }
    }else if(detail>0.){
        let tilt=vec2f(.55,-.86);
        let stone=ground((v.world.xz+tilt*v.world.y)/8.5,0,
            (dx.xz+tilt*dx.y)/8.5,(dy.xz+tilt*dy.y)/8.5);
        let grain=clamp(dot(stone.base,vec3f(3.2)),.46,1.83);
        let moss=smoothstep(.55,.78,noise(v.world.xz*.74))*saturate(normal.y);
        color*=mix(vec3f(1.),mix(vec3f(grain),vec3f(.62,.91,.37),moss)*stone.arm.r,detail);
        normal=normalize(normal+detail*.53*vec3f(stone.normal.x,0.,-stone.normal.y));
        rough=mix(rough,stone.arm.g,detail);
    }
    let tide=select(1.-smoothstep(1.,6.,v.world.y),1.-smoothstep(.28,1.52,v.world.y),v.radius>0.);
    let wet=max(tide,.7*wetness(v.world.xz));
    color*=1.-.47*wet;
    let beam=direct_light(v.world)*subject_shadow(v.world+.03*normal);
    let fill=vec3f(.29,.4,.56)*(.57+.43*normal.y)*sky_fill(normal,v.world.y);
    let rgb=color*(fill+local_light(v.world,normal))+beam*sunlight_brdf(color,normal,view,max(.24,rough-.35*wet),0.,saturate(dot(normal,f.key.xyz)),sun_at(v.world.y));
    return ScenePixel(vec4f(composite(rgb,v.clip.xy/vec2f(f.right.w,f.up.w),dist),0.),1./v.clip.w);
}
