/* XENO-SHARP-P (#P exact partition function) - independent re-implementation.
   The original test_sharpp.c was not provided. This implements the v9.0 spec:
     Pass 1: exact E_min over all 2^M states.
     Pass 2: lnZ(beta) = -beta E_min + ln sum_{E<=E_min+28/beta} e^{-beta(E-E_min)}
             plus exact magnetizations <sigma_i> and ground-state degeneracy Omega.
   Enumerated with Gray-code O(M) energy updates, parallel over high-bit blocks.
   The full (unwindowed) sum is the brute-force reference, so the windowed sum and
   the magnetizations can be checked against it on the SAME instance.
   Note: absolute F / Omega are instance-specific; without the original J matrix
   they cannot match the document, but the method's exactness can. */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <omp.h>

static double now_ms(void){ struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts); return ts.tv_sec*1000.0+ts.tv_nsec*1e-6; }

static int M, TB, LB;
static double J[30][30], H[30];

static uint64_t rs = 0x9E3779B97F4A7C15ULL;
static inline uint64_t sm64(void){ uint64_t z=(rs+=0x9E3779B97F4A7C15ULL); z=(z^(z>>30))*0xBF58476D1CE4E5B9ULL; z=(z^(z>>27))*0x94D049BB133111EBULL; return z^(z>>31); }
static double drand(void){ return (double)(sm64()>>11)/9007199254740992.0; }

/* block base: high TB bits from block index, low bits = +1 */
static void base_state(int block, double *s, double *E, double *f){
    for(int i=0;i<M;i++) s[i]=1.0;
    for(int b=0;b<TB;b++){ int bit=(block>>b)&1; s[TB-1-b] = bit? -1.0 : 1.0; } /* high bits = indices TB..M-1? use top bits */
    /* redo: assign high bits to indices M-1-b for clarity */
    for(int i=0;i<M;i++) s[i]=1.0;
    for(int b=0;b<TB;b++){ int idx = M-1-b; int bit=(block>>b)&1; s[idx]= bit? -1.0: 1.0; }
    double e=0.0;
    for(int i=0;i<M;i++) e+=H[i]*s[i];
    for(int i=0;i<M;i++) for(int j=i+1;j<M;j++) e+=J[i][j]*s[i]*s[j];
    *E=e;
    for(int k=0;k<M;k++){ double fk=H[k]; for(int j=0;j<M;j++) if(j!=k) fk+=J[k][j]*s[j]; f[k]=fk; }
}

int main(int argc, char **argv){
    M = (argc>1)? atoi(argv[1]) : 24;
    double betas[2] = {4.0, 12.0};
    int do_full = (M<=24);
    TB = (M>18)? (M-18) : 2; if(TB>10) TB=10;  /* block count 2^TB, low bits LB=M-TB */
    LB = M - TB;
    rs = 0x1234567ULL ^ (uint64_t)M;
    for(int i=0;i<M;i++){ H[i]=0.0; for(int j=i+1;j<M;j++){ double v=drand(); double jj = (v<0.25)?-1.0:(v<0.5)?-0.5:(v<0.75)?0.5:1.0; J[i][j]=jj; J[j][i]=jj; } }
    long long total = 1LL<<M;
    int nblocks = 1<<TB;
    printf("=== XENO-SHARP-P (re-implementation) M=%d qubits, %lld states, %d blocks x %d ===\n", M, total, nblocks, 1<<LB);

    double t0=now_ms();
    double Emin = 1e300;
    #pragma omp parallel for reduction(min:Emin) schedule(dynamic)
    for(int b=0;b<nblocks;b++){
        double s[30], f[30], E; base_state(b,s,&E,f);
        double emin=E;
        int lim=1<<LB;
        for(int i=1;i<lim;i++){
            int k=__builtin_ctz(i);
            E += -2.0*s[k]*f[k];
            double olds=s[k]; s[k]=-s[k]; double ds=s[k]-olds;
            for(int j=0;j<M;j++) f[j]+=J[k][j]*ds;
            if(E<emin) emin=E;
        }
        if(emin<Emin) Emin=emin;
    }
    printf("Pass1 E_min = %.10f  (%.1f ms)\n", Emin, now_ms()-t0);

    for(int bi=0; bi<2; bi++){
        double beta = betas[bi];
        double cutoff = Emin + 28.0/beta;
        double Z=0, Esum=0, mag[30]; memset(mag,0,sizeof(mag));
        long long nsurv=0, ngs=0;
        double Zf=0, Ef=0, magf[30]; memset(magf,0,sizeof(magf)); long long ngsf=0;
        t0=now_ms();
        #pragma omp parallel
        {
            double lZ=0,lE=0,lmag[30]; memset(lmag,0,sizeof(lmag)); long long ln=0,lgs=0;
            double lZf=0,lEf=0,lmagf[30]; memset(lmagf,0,sizeof(lmagf)); long long lgsf=0;
            #pragma omp for schedule(dynamic)
            for(int b=0;b<nblocks;b++){
                double s[30], f[30], E; base_state(b,s,&E,f);
                int lim=1<<LB;
                for(int i=0;i<lim;i++){
                    if(i>0){ int k=__builtin_ctz(i); E += -2.0*s[k]*f[k]; double olds=s[k]; s[k]=-s[k]; double ds=s[k]-olds; for(int j=0;j<M;j++) f[j]+=J[k][j]*ds; }
                    if(E<=cutoff){ double w=exp(-beta*(E-Emin)); lZ+=w; lE+=w*E; for(int d=0;d<M;d++) lmag[d]+=w*s[d]; ln++; if(E==Emin) lgs++; }
                    if(do_full){ double w=exp(-beta*(E-Emin)); lZf+=w; lEf+=w*E; for(int d=0;d<M;d++) lmagf[d]+=w*s[d]; if(E==Emin) lgsf++; }
                }
            }
            #pragma omp critical
            { Z+=lZ; Esum+=lE; for(int d=0;d<M;d++) mag[d]+=lmag[d]; nsurv+=ln; ngs+=lgs;
              Zf+=lZf; Ef+=lEf; for(int d=0;d<M;d++) magf[d]+=lmagf[d]; ngsf+=lgsf; }
        }
        double F = Emin - log(Z)/beta;
        double Eavg = Esum/Z;
        double S = beta*(Eavg - F);
        double Omega = exp(S);
        printf("[beta=%.1f] window: survivors=%lld (%.6f%%) | F=%.10f | Omega_eff=%.6f (S=%.6f) | GS_degeneracy=%lld | %.1f ms\n",
               beta, nsurv, 100.0*nsurv/total, F, Omega, S, ngs, now_ms()-t0);
        if(do_full){
            double Ff = Emin - log(Zf)/beta;
            double maxmag=0; for(int d=0;d<M;d++){ double mw=mag[d]/Z, mf=magf[d]/Zf; double e=fabs(mw-mf); if(e>maxmag) maxmag=e; }
            printf("          full : F=%.10f | GS_degeneracy=%lld | max_mag_err(vs full)=%.3e | |F-Ffull|=%.3e\n",
                   Ff, ngsf, maxmag, fabs(F-Ff));
        }
    }
    return 0;
}
