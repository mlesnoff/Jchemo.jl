"""
    rda(; kwargs...)
    rda(X, y; kwargs...)
    rda(X::AbstractMatrix{Q}, y::AbstractVector{String}, weights::ProbabilityWeights{Q}; kwargs...) where {Q<:Float}
Regularized discriminant analysis (RDA).
* `X` : X-data (n, p).
* `y` : Univariate class membership (n). Must be a vector of `String`.
* `weights` : Weights (n) of the observations. Must be of type `ProbabilityWeights` (see e.g., function `pweight`).
Keyword arguments:
* `prior` : Type of prior probabilities for class membership. Possible values are: `:prop` (proportionnal), 
    `:unif` (uniform), or a vector (of length equal to the number of classes) giving the prior weight for each class 
    (in case of vector, it must be sorted in the same order as `mlev(y)`).
* `alpha` : Scalar (∈ [0, 1]) defining the continuum between QDA (`alpha = 0`) and LDA (`alpha = 1`).
* `lb` : Ridge regularization parameter "lambda" (>= 0).
* `simpl` : Boolean. See function `logdnorm`. 
* `scalx` : Symbol defining the column scaling of `X`. Possible values are: `:none` (default), 
    `:std` (uncorrected STD), `:prt` (Pareto), and `:mad` (MAD).

Let us note W the (corrected) pooled within-class covariance matrix and Wi the (corrected) within-class 
covariance matrix of class i. The regularization is done by the two following successive steps (for each class i):
1) Continuum between QDA and LDA: Wi(1) = (1 - `alpha`) * Wi + `alpha` * W       
2) Ridge regularization: Wi(2) = Wi(1) + `lb` * I
Then the QDA algorithm is run on matrices {Wi(2)}.

Function `rda` is slightly different from the regularization expression used by Friedman 1989 (Eq.18): the choice is 
to shrink the covariance matrices Wi(2) to the diagonal of the Idendity matrix (ridge regularization; e.g., Guo 
et al. 2007).  

Particular cases:
* `alpha` = 1 & `lb` = 0 : LDA
* `alpha` = 0 & `lb` = 0 : QDA
* `alpha` = 1 & `lb` > 0 : Penalized LDA (Hastie et al 1995) with diagonal regularization matrix

See functions `lda` and `qda` for other details (arguments `weights`and `prior`).

# References
Friedman JH. Regularized Discriminant Analysis. Journal of the American Statistical Association. 1989; 
84(405):165-175. doi:10.1080/01621459.1989.10478752.

Guo Y, Hastie T, Tibshirani R. Regularized linear discriminant analysis and its application in microarrays. 
Biostatistics. 2007; 8(1):86-100. doi:10.1093/biostatistics/kxj035.

Hastie, T., Buja, A., Tibshirani, R., 1995. Penalized Discriminant Analysis. The Annals of Statistics 23, 73–102.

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

alpha = .5
lb = 1e-8
model = rda(; alpha, lb)
fit!(model, Xtrain, ytrain)
@names model
@names fitm = model.fitm
fitm.lev
fitm.ni
fitm.priors

res = predict(model, Xtest) ;
@names res
@head res.posterior
@head res.pred
errp(res.pred, ytest)
conf(res.pred, ytest).cnt
```
""" 
rda(; kwargs...) = JchemoModel(rda, nothing, kwargs)

function rda(X, y; kwargs...)
    X = ensure_mat(X)
    y = ensure_vec(y)
    Q = eltype(X)
    prior = recovkw(ParRda{Q}, kwargs).par.prior
    weights = pweightcla(Q, y; prior)
    rda(X, y, weights; kwargs...)
end

function rda(X::AbstractMatrix{Q}, y::AbstractVector{String}, weights::ProbabilityWeights{Q}; kwargs...) where {Q<:Float}  
    par = recovkw(ParRda{Q}, kwargs).par
    @assert 0 <= par.alpha <= 1 "Argument 'alpha' must ∈ [0, 1]."
    @assert par.lb >= 0 "lb must be in >= 0"
    n, p = size(X)
    csx = cscale(X, weights; centrx = :none, scalx = par.scalx)
    transf!(csx, X)
    res = matW(X, y, weights)
    ni = res.ni
    lev = res.lev
    nlev = length(lev)
    priors = aggsumv(weights.values, y).val 
    fitm = list(nlev)
    ct = similar(X, nlev, p)
    Id = I(p)
    fitm = list(Logdnorm, nlev)
    res.W .*= n / (n - nlev)    # unbiased estimate
    A = par.lb * Id
    @inbounds for i in eachindex(lev) 
        s = findall(y .== lev[i])
        ct[i, :] = colmean(vrow(X, s), pweight(weights.values[s]))   
        @. res.Wi[i] = (1 - par.alpha) * res.Wi[i] + par.alpha * res.W
        @. res.Wi[i] = res.Wi[i] + A
        fitm[i] = logdnorm(ct[i, :], res.Wi[i]; simpl = par.simpl) 
    end
    Rda(fitm, res.Wi, ct, ni, priors, lev, csx, weights, par)
end

"""
    predict(object::Rda, X)
Compute y-predictions from a fitted model.
* `object` : The fitted model.
* `X` : X-data for which predictions are computed.
""" 
function predict(object::Rda, X)
    X = ensure_mat(X)
    m = nro(X)
    lev = object.lev
    nlev = length(lev) 
    logdens = similar(X, m, nlev)
    @inbounds for i in eachindex(lev)
        logdens[:, i] .= vec(predict(object.fitm[i], fscale(X, object.csx.scales)).pred)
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

