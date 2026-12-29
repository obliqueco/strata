struct TraceNode {
    low:vec3f, leaf:u32,
    high:vec3f, escape:u32,
}
struct TraceTriangle {
    origin:vec3f, material:u32,
    edge_u:vec3f, uv0:u32,
    edge_v:vec3f, uv1:u32,
    normal:vec3f, uv2:u32,
}
struct RayHit {
    distance_m:f32,
    triangle:u32,
    barycentric:vec2f,
}
@group(0) @binding(48) var<storage,read> trace_nodes:array<TraceNode>;
@group(0) @binding(49) var<storage,read> trace_triangles:array<TraceTriangle>;

const NO_HIT=0xffffffffu;

fn traverse_bvh(root:u32,o:vec3f,d:vec3f,near:f32,prior:RayHit,any_hit:bool)->RayHit {
    var hit=prior;
    let inv=select(vec3f(-1.),vec3f(1.),d>=vec3f(0.))/max(abs(d),vec3f(1e-20));
    var cursor=root;
    let end=trace_nodes[root].escape;
    while(cursor<end) {
        let node=trace_nodes[cursor];
        let a=(node.low-o)*inv;
        let b=(node.high-o)*inv;
        let lo=min(a,b);
        let hi=max(a,b);
        let enter=max(max(lo.x,lo.y),max(lo.z,near));
        let leave=min(min(hi.x,hi.y),min(hi.z,hit.distance_m));
        if(enter>leave){
            cursor=node.escape;
            continue;
        }
        cursor++;
        if(node.leaf==0u){continue;}
        let first=node.leaf>>3u;
        let count=node.leaf&7u;
        for(var i=first;i<first+count;i++){
            let tri=trace_triangles[i];
            let h=cross(d,tri.edge_v);
            let det=dot(tri.edge_u,h);
            if(abs(det)<1e-9){continue;}
            let reciprocal=1./det;
            let s=o-tri.origin;
            let q=cross(s,tri.edge_u);
            let u=dot(s,h)*reciprocal;
            let v=dot(d,q)*reciprocal;
            let t=dot(tri.edge_v,q)*reciprocal;
            if(u>=0. && v>=0. && u+v<=1. && t>=near && t<hit.distance_m){
                hit=RayHit(t,i,vec2f(u,v));
                if(any_hit){return hit;}
            }
        }
    }
    return hit;
}

fn trace_from(root:u32,o:vec3f,d:vec3f,near:f32,prior:RayHit)->RayHit {
    return traverse_bvh(root,o,d,near,prior,false);
}

fn occluded(root:u32,o:vec3f,d:vec3f,near:f32,far:f32)->bool {
    let hit=traverse_bvh(root,o,d,near,RayHit(far,NO_HIT,vec2f(0.)),true);
    return hit.triangle!=NO_HIT;
}

fn trace(o:vec3f,d:vec3f,near:f32,far:f32)->RayHit {
    return trace_from(0u,o,d,near,RayHit(far,NO_HIT,vec2f(0.)));
}

fn hit_uv(tri:TraceTriangle,hit:RayHit)->vec2f {
    let a=unpack2x16unorm(tri.uv0);
    let b=unpack2x16unorm(tri.uv1);
    let c=unpack2x16unorm(tri.uv2);
    return a+(b-a)*hit.barycentric.x+(c-a)*hit.barycentric.y;
}
