## Results

This new implementation relies less on the existing particle structures, and instead builds an object which tracks parameter particles as well as other parameters localized to the algorithm. This new struct is called `DensityTemperedSMC` and allows us to reweight, rejuvenate, and resample with more direct control thus relying less on the`Particles` struct as previously implemented.

Suppose we are given the following model, as input for the density tempered Sequential Monte Carlo. For simplicity, we use a truncated multivariate normal for the prior distribution, although this is subject to change since Duan & Fulop propose that variances be converted to `log(σ²)` and mapped on a standard multivariate normal distribution.

```julia
test_params = LinearGaussian(0.8,0.5,1.0,1.0)
test_model  = StateSpaceModel(test_params)
x,y = simulate(test_model,50)

prior(μ,Σ) = TruncatedMvNormal(μ,Σ,[-1.0,-1.0,0.0,0.0],[1.0,1.0,Inf,Inf])
linGauss(A,B,Q,R) = LinearGaussian(A,B,Q,R)
```

Running the algorithm for `N=100` and `M=100` yields the following results.

```julia
> θ,w = densityTemperedSMC(100,100,y,prior,[0.3,0.4,1.0,1.0],linGauss)
  ξ[1]  = 0.005567
  ξ[2]  = 0.011133
  ξ[3]  = 0.016699
  ξ[4]  = 0.022266
  ξ[5]  = 0.086252
  ξ[6]  = 0.150239
  ξ[7]  = 0.291347
  ξ[8]  = 0.432456
  ξ[9]  = 0.573565
  ξ[10] = 0.714674
  ξ[11] = 0.855783
  ξ[12] = 1.000000

> mean(reduce(hcat,θ),weights(w),2)
  θ[1] = -0.316553
  θ[2] =  0.116423
  θ[3] =  1.330498
  θ[4] =  0.153268
```
While the mean over the final particle cloud is lacking, the tempering scheme works as intended. Therefore, I can shift focus to correcting the particle movement across the algorithm.