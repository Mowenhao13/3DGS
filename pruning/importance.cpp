#include <algorithm>
#include <vector>
#include <cmath>
#include <cstring>
using namespace std;
struct P {int id;float z,x,y,X,Y,a,b,c,op,co[3];};
struct V {float x,y,z;};
inline float dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
inline V rot(const float* m, V v){
 return {m[0]*v.x+m[1]*v.y+m[2]*v.z,m[3]*v.x+m[4]*v.y+m[5]*v.z,m[6]*v.x+m[7]*v.y+m[8]*v.z};
}
#if defined(_WIN32)
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif
API int importance(const float *s,int n,const float *M, const float *C, int w,int h, float fx,float fy,float cx,float cy, float *out, float dirsign, float* score){
 vector<P> pts;pts.reserve(n/2);memset(out,0,w*h*4*sizeof(float));
 const float lo=1.f/255;
 for(int i=0;i<n;i++,s+=23){
  V d={s[0]-C[0],s[1]-C[1],s[2]-C[2]},p=rot(M,d);
  if(p.z<0.01f)continue;
  float op=1.f/(1+expf(-s[15]));if(op<lo)continue;
  float x=fx*p.x/p.z+cx-.5f,y=fy*p.y/p.z+cy-.5f;
  float t=s[19],u=s[20],v=s[21],r=s[22],g=2.f/(t*t+u*u+v*v+r*r);
  V cols[3]={rot(M,{1-g*(v*v+r*r),g*(u*v+t*r),g*(u*r-t*v)}),rot(M,{g*(u*v-t*r),1-g*(u*u+r*r),g*(v*r+t*u)}),rot(M,{g*(u*r+t*v),g*(v*r-t*u),1-g*(u*u+v*v)})};
  V jx={fx/p.z,0,-fx/p.z*clamp(p.x/p.z,-1.3f*w/(2*fx),1.3f*w/(2*fx))};
  V jy={0,fy/p.z,-fy/p.z*clamp(p.y/p.z,-1.3f*h/(2*fy),1.3f*h/(2*fy))};
  float a=.3f,b=0,c=.3f;
  for(int k=0;k<3;k++){
   float sc=expf(s[16+k]);float dx=dot(jx,cols[k])*sc,dy=dot(jy,cols[k])*sc;
   a+=dx*dx;b+=dx*dy;c+=dy*dy;
  }
  float det=a*c-b*b;if(det<=1e-8f)continue;
  float rad2=2*logf(op*255.f);float X=sqrtf(a*rad2),Y=sqrtf(c*rad2);
  if(x+X<0||x-X>w-1||y+Y<0||y-Y>h-1)continue;
  P q={i,p.z,x,y,X,Y,c/det,-b/det,a/det,op,{}};
  float sh=.4886025119f*dirsign/sqrtf(dot(d,d));
  for(int k=0;k<3;k++) q.co[k]=max(.5f+.2820947918f*s[3+k]+sh*(-d.y*s[6+3*k]+d.z*s[7+3*k]-d.x*s[8+3*k]),0.f);
  pts.push_back(q);
 }
 sort(pts.begin(),pts.end(),[](const P&a,const P&b){return a.z<b.z;});
 for(auto& p:pts){
  int xl=max(0,(int)ceilf(p.x-p.X)),xu=min(w-1,(int)floorf(p.x+p.X));
  int yl=max(0,(int)ceilf(p.y-p.Y)),yu=min(h-1,(int)floorf(p.y+p.Y));
  for(int j=yl;j<=yu;j++){
   float dy=j-p.y,bb=2*p.b*dy,cc=p.c*dy*dy;
   for(int i=xl;i<=xu;i++){
    float *a=out+4*(j*w+i);
    if(a[3]>.9999f)continue;
    float dx=i-p.x, d=(dx*p.a+bb)*dx+cc;
    float alpha=min(.999f,p.op*expf(-.5f*d));
    if(alpha<lo)continue;
    float wt=(1.f-a[3])*alpha;
    score[p.id]+=wt; a[0]+=wt*p.co[0];a[1]+=wt*p.co[1];a[2]+=wt*p.co[2];a[3]+=wt;
   }
  }
 }
 return pts.size();
}
