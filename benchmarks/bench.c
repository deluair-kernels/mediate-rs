// Same three centered reductions, four lanes and HC0 influence equations as Rust.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double sum(const double x[4]) {
    return x[0]+x[1]+x[2]+x[3];
}

static void fit(size_t n, const double *t, const double *m, const double *y, double *result) {
    double N[4]={0}, M0[4]={0}, M1[4]={0}, Y0[4]={0}, Y1[4]={0}, bad[4]={0};
    #pragma clang loop unroll_count(4)
    for(size_t i=0;i<n;i++) {
        int k=i%4;
        double a=t[i],u=1-a;
        N[k]+=a;
        M0[k]+=u*m[i]; M1[k]+=a*m[i];
        Y0[k]+=u*y[i]; Y1[k]+=a*y[i];
        bad[k]+=fabs(a*u);
    }
    double nt=sum(N),nc=n-nt;
    if(sum(bad)!=0 || nt<2 || nc<2) exit(2);
    double m0=sum(M0)/nc,m1=sum(M1)/nt,y0=sum(Y0)/nc,y1=sum(Y1)/nt;
    double delta=m1-m0,te=y1-y0;
    double S0[4]={0}, S1[4]={0}, C[4]={0};
    #pragma clang loop unroll_count(4)
    for(size_t i=0;i<n;i++) {
        int k=i%4;
        double x=m[i]-m1;
        S0[k]+=(1-t[i])*(m[i]-m0)*(m[i]-m0);
        S1[k]+=t[i]*x*x;
        C[k]+=t[i]*x*(y[i]-y1);
    }
    double ss1=sum(S1);
    if(sum(S0)<=0 || ss1<=0) exit(2);
    double slope=sum(C)/ss1,nie=delta*slope,wt=1/nt,wc=1/nc,ds=delta/ss1;
    double T[4]={0}, D[4]={0}, I[4]={0};
    #pragma clang loop unroll_count(4)
    for(size_t i=0;i<n;i++) {
        int k=i%4;
        double a=t[i],w=a*(wt+wc)-wc;
        double dm=m[i]-(m0+a*delta),dy=y[i]-(y0+a*te);
        double total=w*dy,indirect=dm*(w*slope+a*ds*(dy-slope*dm));
        double direct=total-indirect;
        T[k]+=total*total; D[k]+=direct*direct; I[k]+=indirect*indirect;
    }
    result[0]=te; result[1]=te-nie; result[2]=nie;
    result[3]=sqrt(sum(T)); result[4]=sqrt(sum(D)); result[5]=sqrt(sum(I));
    for(int k=0;k<6;k++) if(!isfinite(result[k])) exit(2);
}

int main(void) {
    FILE *f=fopen("input.csv","r");
    char line[256];
    if(!f || !fgets(line,sizeof line,f)) return 1;
    size_t n=0,cap=16384;
    double *t=malloc(cap*sizeof(double)),*m=malloc(cap*sizeof(double)),*y=malloc(cap*sizeof(double));
    while(fgets(line,sizeof line,f)) {
        if(n==cap) {
            cap*=2;
            t=realloc(t,cap*sizeof(double)); m=realloc(m,cap*sizeof(double)); y=realloc(y,cap*sizeof(double));
        }
        if(!t || !m || !y) return 1;
        char *p;
        t[n]=strtod(line,&p);
        if(*p!=',') return 1;
        m[n]=strtod(p+1,&p);
        if(*p!=',') return 1;
        y[n]=strtod(p+1,&p);
        if(*p!='\n') return 1;
        n++;
    }
    fclose(f);
    double result[6];
    struct timespec a,b;
    clock_gettime(CLOCK_MONOTONIC,&a);
    fit(n,t,m,y,result);
    clock_gettime(CLOCK_MONOTONIC,&b);
    printf("%.9f",(b.tv_sec-a.tv_sec)*1e3+(b.tv_nsec-a.tv_nsec)*1e-6);
    for(int i=0;i<6;i++) printf(" %.17g",result[i]);
    puts("");
    free(t);free(m);free(y);
}
