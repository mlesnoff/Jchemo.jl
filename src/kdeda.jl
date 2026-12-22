"""
    kdeda(; kwargs...)
    kdeda(X, y; kwargs...)
    kdeda(X::AbstractMatrix{Q}, y::Vector{String}, weights::ProbabilityWeights{Q}; kwargs...) where {Q<:Float}
Discriminant analysis using non-parametric kernel Gaussian density estimation (KDEDA).
* `X` : X-data (n, p).
* `y` : Univariate class membership (n). Must be a vector of `String`.
Keyword arguments:
* `prior` : Type of prior probabilities for class membership. Possible values are: `:prop` (proportionnal), 
    `:unif` (uniform), or a vector (of length equal to the number of classes) giving the prior weight for each class 
    (in case of vector, it must be sorted in the same order as `mlev(y)`).
* Keyword arguments of function `logdkern` (bandwidth definition) can also be specified here.

Same as function `qda` except that class densities are estimated from function `logdkern` instead of function `logdnorm`. 

# Examples
```julia
using Jchemo, JchemoData, JLD2
path_jdat = dirname(dirname(pathof(JchemoData)))
db = joinpath(path_jdat, "data/iris.jld2")
@load db dat
@names dat
@head dat.X
X = dat.X[:, 1:4]
y = dat.X[:, 5]
n = nro(X)
ntest = 30
s = samprand(n, ntest)
Xtrain = X[s.train, :]
ytrain = y[s.train]
Xtest = X[s.test, :]
ytest = y[s.test]
ntrain = n - ntest
(ntot = n, ntrain, ntest)
tab(ytrain)
tab(ytest)

prior = :unif
#prior = :prop
model = kdeda(; prior)
fit!(model, Xtrain, ytrain)
@names model
@names fitm = model.fitm 
typeof(fitm)
@names fitm
typeof(fitm.fitm) 

fitm.lev
fitm.ni
fitm.priors

res = predict(model, Xtest) ;
@names res
@head res.posterior
@head res.pred
errp(res.pred, ytest)
conf(res.pred, ytest).cnt

model = kdeda(; prior, a = .5) 
#model = kdeda(; prior, h = .1) 
fit!(model, Xtrain, ytrain)
model.fitm.fitm[1].H
```
""" 
kdeda(; kwargs...) = JchemoModel(kdeda, nothing, kwargs)

function kdeda(X, y; kwargs...)
    X = ensure_mat(X)
    y = ensure_vec(y)
    Q = eltype(X)
    prior = recovkw(ParKdeda{Q}, kwargs).par.prior
    weights = pweightcla(Q, y; prior)
    kdeda(X, y, weights; kwargs...) 
end

function kdeda(X::AbstractMatrix{Q}, y::Vector{String}, weights::ProbabilityWeights{Q}; kwargs...) where {Q<:Float} 
    # To do: add scaling X?
    par = recovkw(ParKdeda{Q}, kwargs).par
    ni = tab(y).n
    priors = aggsumv(weights.values, y).val
    lev = mlev(y)
    nlev = length(lev)
    # End
    fitm = list(Logdkern, nlev)
    @inbounds for i in eachindex(lev)
        s = y .== lev[i]
        fitm[i] = logdkern(vrow(X, s); h = par.h, a = par.a)
    end
    Kdeda(fitm, ni, priors, lev, par)
end

function predict(object::Kdeda, X)
    X = ensure_mat(X)
    m = nro(X)
    lev = object.lev
    nlev = length(lev) 
    logdens = similar(X, m, nlev)
    @inbounds for i in eachindex(lev)
        logdens[:, i] .= vec(predict(object.fitm[i], X).pred)
    end
    # Posteriors using log-sum-exp trick
    post = reshape(log.(object.priors), 1, :) .+ logdens  # scores
    post .= post .- maximum(post; dims = 2)               # shifted
    post = exp.(post)                                     # unnormalized
    post = post ./ rowsum(post)                           # posterior
    # End
    v =  mapslices(argmax, post; dims = 2)   # if equal, argmax takes the first
    pred = reshape(recod_indbylev(vec(v), lev), m, 1)
    (pred = pred, logdens, posterior = post)    
end
    
