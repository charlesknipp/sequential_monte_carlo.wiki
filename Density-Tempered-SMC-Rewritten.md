## Results

This new implementation relies less on the existing particle structures, and instead builds an object which tracks parameter particles as well as other parameters localized to the algorithm. This new struct is called `DensityTemperedSMC` and allows us to reweight, rejuvenate, and resample with more direct control thus relying less on the`Particles` struct as previously implemented.

Suppose we are given the following model, as input for the density tempered Sequential Monte Carlo. For simplicity, we use a truncated multivariate normal for the prior distribution, although this is subject to change since Duan & Fulop propose that variances be converted to `log(σ²)` and mapped on a standard multivariate normal distribution.

```julia
test_params = LinearGaussian(0.8,0.5,1.0,1.0)
test_model  = StateSpaceModel(test_params)
x,y = simulate(test_model,1000)

prior(μ,Σ) = TruncatedMvNormal(μ,Σ,[-1.0,-1.0,0.0,0.0],[1.0,1.0,Inf,Inf])
linGauss(A,B,Q,R) = LinearGaussian(A,B,Q,R)
```

Running the algorithm for `N=100` and `M=100` yields the following results.

```julia
> θ,w = densityTemperedSMC(100,100,y,prior,[0.3,0.4,1.0,1.0],linGauss)
  ξ[1] = 0.003375
  ξ[2] = 0.006750
  ξ[3] = 0.010125
  ξ[4] = 0.013500
  ξ[5] = 0.016877
  ξ[6] = 0.044078
  ξ[7] = 0.083502
  ξ[8] = 0.179771
  ξ[9] = 0.392880
 ξ[10] = 0.607459
 ξ[11] = 0.836569
 ξ[12] = 1.000000

> mean(reduce(hcat,θ),weights(w),2)
  θ[1] =  0.814820
  θ[2] =  0.488320
  θ[3] =  0.905773
  θ[4] =  0.993752
```