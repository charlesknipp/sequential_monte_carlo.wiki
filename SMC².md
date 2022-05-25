## Performance and Accuracy

Since I rewrote the algorithm, both its performance and accuracy have increased tenfold. The new particle filter implementation pays dividends, it facilitates quick computations via a far less memory intense operation. Furthermore smc² is now completely integrated and allows for a tremendous amount of flexibility. This also makes debugging a lot easier since the algorithm is based on an `SMC²` object type.

The test case demonstrated below is a simulated linear Gaussian state space model with a propagation coefficient `A = 0.6` and a measurement coefficient `B = 0.8`. The errors `Q` and `R` are unit variance, and the initial distribution for `x[0] = Normal(0.0,1.0)`.

The parameters we seek to estimate are `θ = [A,B,exp(Q),exp(R)]` taking the initial distribution as given. To start the model, we guess `θ[0] = [0.8,0.5,1.0,1.0]` and construct a model with the prior structured as follows:

* `A ~ Truncated(Normal(0,1),-1,1)`
* `B ~ Truncated(Normal(0,1),-1,1)`
* `exp(Q) ~ Normal(0,2)`
* `exp(R) ~ Normal(0,2)`

More complex priors are encouraged, and certainly capable with no further changes to the algorithm. This is only to serve as a demonstration and not represent actual empirical analysis.

For 50 simulated latent states, we ran smc² with a chain length of 5 and resample threshold of 0.5. The following represents the ess at each time t.

```
ess = 60.24543  [rejuvenating]   acc ratio: 0.35
ess = 71.53602  [rejuvenating]   acc ratio: 0.26
ess = 46.56324  [rejuvenating]   acc ratio: 0.29
ess = 80.66551
ess = 61.40496  [rejuvenating]   acc ratio: 0.16
ess = 84.97899
ess = 71.01800  [rejuvenating]   acc ratio: 0.17
ess = 88.09475
ess = 69.98569  [rejuvenating]   acc ratio: 0.13
ess = 89.55817
ess = 73.70968  [rejuvenating]   acc ratio: 0.12
ess = 86.32141
ess = 70.29196  [rejuvenating]   acc ratio: 0.11
ess = 91.47370
ess = 81.73005
ess = 73.82019  [rejuvenating]   acc ratio: 0.14
ess = 89.59733
ess = 78.94937  [rejuvenating]   acc ratio: 0.1
ess = 92.92311
ess = 87.29939
ess = 81.11370
ess = 75.11711  [rejuvenating]   acc ratio: 0.08
ess = 91.02024
ess = 81.00834
ess = 69.77939  [rejuvenating]   acc ratio: 0.05
ess = 73.03385  [rejuvenating]   acc ratio: 0.05
ess = 30.08564  [rejuvenating]   acc ratio: 0.02
ess = 55.10421  [rejuvenating]   acc ratio: 0.03
ess = 85.21369
ess = 63.77104  [rejuvenating]   acc ratio: 0.04
ess = 85.82121
ess = 73.73441  [rejuvenating]   acc ratio: 0.04
ess = 87.90531
ess = 75.15937  [rejuvenating]   acc ratio: 0.02
ess = 86.99848
ess = 76.40985  [rejuvenating]   acc ratio: 0.01
ess = 86.81783
ess = 61.20629  [rejuvenating]   acc ratio: 0.04
ess = 62.73483  [rejuvenating]   acc ratio: 0.04
ess = 82.13514
ess = 69.59146  [rejuvenating]   acc ratio: 0.02
ess = 84.05893
ess = 74.56069  [rejuvenating]   acc ratio: 0.05
ess = 80.29501
ess = 69.69211  [rejuvenating]   acc ratio: 0.02
ess = 85.43517
ess = 80.69921
ess = 67.00827  [rejuvenating]   acc ratio: 0.01
ess = 82.75418
ess = 68.58121  [rejuvenating]   acc ratio: 0.0
```

Finally, we see that the mean of the resulting particle set returns parameters which closely resemble those of the simulated model. They are not perfect by any means, but for a such as small benchmark it looks promising.

```julia
> show(θ)
4-element Vector{Float64}:
 0.6221771149487447
 0.501977555589655
 1.8186151890182405
 1.0058065110090477
```