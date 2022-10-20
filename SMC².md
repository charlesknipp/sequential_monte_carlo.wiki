## SMC²

Based on the algorithm presented in [(Chopin, 2012)](https://arxiv.org/pdf/1101.1528.pdf), SMC² performs online estimation of the joint posterior for latent states and model paramters; the process parallels methods akin to particle Markov Chain Monte Carlo (PMCMC) and iterated batch importance sampling (IBIS).

Consider a state space model with latent states `x[t]` and observations `y[t]`; let vector `θ` parameterize the transition density `f(x[t]|θ)` and the observation density `g(x[t]|θ)`. For parameter estimation, let `prior` represent the prior of `θ`. For the filters themselves, let `M` represent the number of `θ` particles and `N` be the number of state particles.

### Algorithm

Like we did for [(Duan & Fulop, 2013)](https://www.tandfonline.com/doi/pdf/10.1080/07350015.2014.940081), there are a handful of required functions to help us understand the algorithm a bit better. For this algorithm, consider only one step `t` of the bootstrap filter defined previously.

The execution of the following function actually performs 2 actions since we denote it as an in-place operation. This means that `x[t]` is modified in-place within the function call, therefore any transformation made in `bootstrap_filter_step!` will carry over to the supplied input. Simply, this function returns a likelihood value `L[t]` in addition to a modified version of the state particles `x[t]`.

```julia
function bootstrap_filter_step!(xt,w,yt,θ)
    N = length(xt)

    # (2.1b) propagate
    for i in 1:N
        xt[i] = rand(f(xt[i],θ))
        w[i]  = pdf(g(xt[i],θ),yt)
    end

    # (2.1c) normalize weights
    Lt = mean(w)
    w /= sum(w)

    # (2.1a) resample
    a  = wsample(1:N,w,N)
    xt = xt[a]

    return Lt
end
```

Like before, we now have sufficient information to properly define SMC². Again this is highly simplified for the sake of documentation, where the actual code for this algorithm far exceeds what is seen below.

```julia
# initialize particles
for m in 1:M
    θ[m]   = rand(prior,M)
    x[m,1] = rand(μ(θ[m]),N)
    w[m]   = 1.0
end

for t in 1:T
    # (3a) perform iteration t of the particle filter
    for m in 1:M
        # note: x[m,t-1] -> x[m,t]
        L[m,t] = bootstrap_filter_step!(x[m,t-1],y[t],θ[m])
        Z[m,t] = Z[m,t-1]*L[m,t]
        w[m]   = w[m]*L[m,t]
    end

    # (3a) update parameter weights
    w /= sum(w)
    ess[t] = 1.0/w^2

    # (3c) degeneracy criterion 
    if ess[t] < M/2
        a = wsample(1:M,S,M)
        θ = θ[a]
        Z[:,t] = Z[a,t]

        # (2.2) define the proposal kernel
        Σ = cov(θ')

        for i in 1:M
            for _ in 1:mcmc_steps
                # (3.2a) sample prop_θ from proposal kernel
                prop_θ = rand(MvNormal(θ[m],Σ))
                
                # (3.2b) run a new filter for prop_θ
                prop_x,prop_Z = bootstrap_filter(N,y[1:t],prop_θ)

                # (3.2c) metropolis hastings kernel
                α  = prop_Z*pdf(prior,prop_θ)
                α /= Z[m,t]*pdf(prior,θ[m])

                if rand() ≤ minimum([1.0,α])
                    θ[m]   = prop_θ
                    Z[m,t] = prop_Z
                    x[m,t] = prop_x
                end
            end

            # reset the weights
            w[m] = 1.0
        end
    end
end
```

The PMCMC kernel chosen is a basic random walk described in section 2.2 of [(Chopin, 2012)](https://arxiv.org/pdf/1101.1528.pdf). Like before, this proposal is symmetric and thus implies that `h(prop_θ|θ[i]) == h(θ[i]|prop_θ)`, simplifying the MH computation.