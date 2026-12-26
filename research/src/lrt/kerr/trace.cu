// Fused counterpart of geometry.rhs, in ingoing Cartesian Kerr-Schild.
// No camera model here. Both paths start from the same PyTorch tetrad.
// Each CUDA thread owns one photon in the current PyTorch stream.
struct V {
    float x,y,z;
    __device__ V operator+(V b) const {return {x+b.x,y+b.y,z+b.z};}
    __device__ V operator-(V b) const {return {x-b.x,y-b.y,z-b.z};}
    __device__ V operator*(float b) const {return {x*b,y*b,z*b};}
    __device__ float dot(V b) const {return x*b.x+y*b.y+z*b.z;}
};
struct State {
    V q,p;
    float t;
    __device__ State operator+(State b) const {return {q+b.q,p+b.p,t+b.t};}
    __device__ State operator*(float b) const {return {q*b,p*b,t*b};}
};
__device__ __forceinline__ float radius(V q, float a) {
    float b=q.dot(q)-a*a;
    return sqrtf(0.5f*(b+sqrtf(b*b+4*a*a*q.z*q.z)));
}
__device__ __forceinline__ State rhs(State s, float e, float a) {
    V q=s.q,p=s.p;
    float r=radius(q,a), ir=1/r, z=q.z*ir;
    float d=r*r+a*a, id=1/d, is=1/(r*r+a*a*z*z), h=r*is;
    V l={(r*q.x+a*q.y)*id, (r*q.y-a*q.x)*id, z};
    V dr={q.x*h,q.y*h,d*z*is};
    V dh=dr*(h*(3*ir-4*r*is));
    dh.z-=2*a*a*h*z*ir*is;
    float b=p.dot(l), k=e+b, f=2*h*k;
    float br=(q.x*p.x+q.y*p.y-2*r*(b-p.z*z))*id-p.z*z*ir;
    V db={(r*p.x-a*p.y)*id, (a*p.x+r*p.y)*id, p.z*ir};
    db=db+dr*br;
    return {p-l*f,dh*(k*k)+db*f,e+f};
}

extern "C" __global__ void trace(
    const float *origins, const float *rays, float *out,
    int n, int pixels, int steps, float fac, float escape, float outer, int feather) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=n) return;
    const float *o=origins+6*(i/pixels);
    const float *k=rays+4*i;
    float e=k[0], a=o[3], inner=o[4], rh=o[5];
    State s={{o[0],o[1],o[2]}, {k[1],k[2],k[3]},0};
    float lz=s.q.x*s.p.y-s.q.y*s.p.x;
    // -1 integration failures, 0 dark past horizon, 1 sky, 2 opaque disk.
    float tag=-1,r=radius(s.q,a);
    V dir={0,0,0};
    // Record a second endpoint only when the first layer is the optically
    // thin outer taper. Opening the taper reveals the actual rays behind it.
    float *dst=out+(feather?16:8)*i;
    bool saved=false;
    if(feather) for(int j=8;j<16;j++) dst[j]=0;
    for(int j=0; j<steps; j++){
        State m1=rhs(s,e,a);
        if(!(m1.t>0 && r>0.02f && isfinite(r))) break;
        if(r>=escape) {
            dir=m1.q*(-rsqrtf(m1.q.dot(m1.q)));
            tag=1; break;
        }
        // Outgoing photons traced to infinite blueshift at the past boundary.
        // Incoming photons at the event horizon can still see the exterior.
        if((fabsf(r-rh)<0.003f && m1.t>12) || m1.t>1500.f) {
            tag=0; break;
        }
        float h=-fac*r/m1.t;
        State m2=rhs(s+m1*(0.5f*h),e,a);
        State m3=rhs(s+m2*(0.5f*h),e,a);
        State m4=rhs(s+m3*h,e,a);
        State next=s+(m1+m4+(m2+m3)*2.f)*(h*(1.f/6.f));
        if(s.q.z*next.q.z<=0 && s.q.z!=next.q.z) {
            // Root on a cubic Hermite interpolant for thin-disk crossings.
            float z0=s.q.z,z1=next.q.z,w=z0/(z0-z1);
            float a1=h*m1.q.z,b1=h*m4.q.z;
            float c=3*(z1-z0)-2*a1-b1,d=2*(z0-z1)+a1+b1;
            w=fminf(1.f,fmaxf(0.f,w-(z0+w*(a1+w*(c+w*d)))/
                                   (a1+w*(2*c+3*w*d)+1.e-25f)));
            float v=1-w;
            State hit=s*(v*v*(1+2*w))+next*(w*w*(1+2*v))+
                      m1*(h*w*v*v)+m4*(-h*v*w*w);
            float rr=radius(hit.q,a);
            if(rr>=inner && rr<=outer){
                dir=hit.q*rsqrtf(hit.q.dot(hit.q));
                if(feather && !saved && rr>.71f*outer) {
                    dst[0]=2; dst[1]=rr; dst[2]=hit.t;
                    dst[3]=dir.x; dst[4]=dir.y; dst[5]=dir.z;
                    dst[6]=e; dst[7]=lz;
                    dst+=8; saved=true;
                    dir={0,0,0};
                } else {
                    tag=2; r=rr; s=hit; break;
                }
            }
        }
        s=next;
        r=radius(s.q,a);
    }
    // Save the first opaque surface or the sky behind the rim.
    dst[0]=tag; dst[1]=tag>=0?r:0; dst[2]=tag>=0?s.t:0;
    dst[3]=dir.x; dst[4]=dir.y; dst[5]=dir.z;
    dst[6]=e; dst[7]=lz;
}
