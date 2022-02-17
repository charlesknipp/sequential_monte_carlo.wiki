### Algorithm Description

Given a state space model with a transition vector x_t, measurement vector y_t, a vector of parameters for the model θ. The transition density is represented by p(x_t|x_{t-1}) and the measurement density is represented by p(y_t|x_t), while the parameters are chosen from a prior density represented by p(θ).

To initialize the algorithm we choose θ_0 from the prior (for a linear Gaussian this is a truncated normal) and construct a particle cloud of N_θ.

```julia
M = N_θ
N = N_x

θ = rand(p(θ_0),M)
X[m,1] = rand(p(x_0|θ[m]),N)

# perform iteration t of the bootstrap filter and reweight θ particles
for t in 2:T
    X[m,t] = bootstrapFilter(θ[m],N,y[t],X[m,t-1])
    logW[m,t] = θ.logw[m,t-1] + X[m,t].logμ
    θ = reweight(θ,logW)

    # MH steps are iterated on a length 10 Markov chain in case of degeneracy
    if θ.ess < 0.5*M
        for _ in 1:length_chain
            θ_new = randomWalk(θ)

            X_new[m,1:t] = bootstrapFilter(θ[m],N,y[1:t],X[m,1:t-1])
            logW_new[m,1:t] = θ_new.logw[m,1:t] + X[m,1:t].logμ
            θ_new = reweight(θ_new,logW_new)

            # X.logμ is the normalizing constant, and p(θ) is the prior
            ratio = (X[t].logμ - X_new[t].logμ) + (log(p(θ)) - log(p(θ_new)))

            if rand() ≤ exp(ratio)
                θ = θ_new
                X[t] = X_new[t]
            end
        end
    end
end
```

The function `bootstrapFilter()` returns an SMC sample X at time t, which computes the log likelihood/normalizing constant Z[t] as is noted in the original SMC^2 paper.