#include <cmath>
#include <vector>
#include <algorithm>
// Ry rotations followed by the ascending CX chain. Reverse the circuit
// with both the state and adjoint to avoid storing intermediate vectors.
extern "C" void gradient(const double* theta, double* g, double* x, double* b,
                         int n, int layers, bool reverse) {
    int N=1<<n;
    for(int t=0;t<layers;t++){
        int l=reverse?layers-1-t:t;
        if(reverse){
            for(int q=n-2;q>=0;q--){
                int h=1<<q;
                for(int i=h;i<N;i+=4*h)for(int j=i;j<i+h;j++){
                    std::swap(x[j],x[j+2*h]); std::swap(b[j],b[j+2*h]);
                }
            }
        }
        for(int p=0;p<n;p++){
            int q=reverse?n-1-p:p, h=1<<q, k=l*n+q;
            double a=theta[k]*(reverse?-.5:.5), c=cos(a), s=sin(a), d=0;
            for(int i=0;i<N;i+=2*h)for(int j=i;j<i+h;j++){
                double u=x[j],v=x[j+h];
                x[j]=c*u-s*v; x[j+h]=s*u+c*v;
                if(reverse){
                    double r=b[j],z=b[j+h];
                    d+=z*u-r*v;
                    b[j]=c*r-s*z; b[j+h]=s*r+c*z;
                }
            }
            if(reverse)g[k]=d;
        }
        if(!reverse)for(int q=0;q<n-1;q++){
            int h=1<<q;
            for(int i=h;i<N;i+=4*h)for(int j=i;j<i+h;j++)std::swap(x[j],x[j+2*h]);
        }
    }
}
