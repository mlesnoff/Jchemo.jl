"""
    clustplsqda(; kwargs...)
    clustplsqda(X, y; kwargs...)
Clustered PLS-QDA.
* `X` : X-data (n, p).
* `y` : Univariate class membership (n). Must be a vector of `String`.
Keyword arguments:
* `nlvdis` : Number of latent variables (LVs) to consider in the global PLS used for the dimension 
    reduction before computing the dissimilarities. If `nlvdis = 0`, there is no dimension reduction.
* `metric` : Type of dissimilarity used to build the clusters (kmeans) and to compute the weights when averaging 
    the `kavg` prototype models. Possible values are (see function `getknn`): `:eucl` (Euclidean), `:mah` (Mahalanobis), 
    and `:cos` (cosine distance). If `:cos`, a spherical kmeans is used.
* `nproto`: Nb. clusters (prototypes) to define.
* `nlv` : Maximum nb. latent variables (LVs) for each prototype model.
* `alpha` : Scalar (∈ [0, 1]) defining the continuum between QDA (`alpha = 0`) and LDA (`alpha = 1`).
* `K` : Nb. folds (segments) in the K-fold cross-validation. 
* `kavg` : Nb. prototype models whose predictions are averaged to compute the final prediction.
* `h` : A scalar defining the shape of the weight function used to average the prototype predictions. The weights are 
    computed by function `winvs`). Lower is h, sharper is the function. See function `winvs` for details (keyword arguments
    `criw` and `squared` of `winvs` can also be specified here).
* `scalx` : Symbol defining the X column scaling. Possible values are: `:none` (default), `:std` (uncorrected STD), 
    `:prt` (Pareto) and `:mad` (MAD). If not `:none`, (a) each column of the global `X` is scaled before 
    the computation of distances and the local model fitting.
* `seed` : Eventual seed for the `Random.MersenneTwister` generator used to initialize the kmeans algorithm. 

Function `clustplsqda` implements the same pipeline as function `clustplsr` except that PLS-QDA 
is used instead of PLSR (and the averaging is replaced by a weighted vote). See `clustplsr` for details.

# Examples
```julia
using Jchemo, JchemoData, JLD2, CairoMakie
path_jdat = dirname(dirname(pathof(JchemoData)))
db = joinpath(path_jdat, "data/forages2.jld2")
@load db dat
@names dat
@head X = dat.X
@head Y = dat.Y
y = Y.typ 
tab(y)
n = nro(X) 
s = Bool.(Y.test)
Xtrain = rmrow(X, s)
ytrain = rmrow(y, s)
Xtest = X[s, :]
ytest = y[s]
ntrain = nro(Xtrain)
ntest = nro(Xtest)
(ntot = n, ntrain, ntest)
tab(ytrain)
tab(ytest)

nproto = 2
nlvdis = 0 ; metric = :eucl
#nlvdis = 10 ; metric = :eucl
#nlvdis = 10 ; metric = :mah
#nlvdis = 0 ; metric = :cos
nlv = 15 ; alpha = .5
kavg = 1
model = clustplsqda(; nlvdis, metric, nproto, nlv, alpha, kavg, seed = 1234) ;
fit!(model, Xtrain, ytrain)
@names model
@names model.fitm

res = predict(model, Xtest) ;
@names res 
@head res.pred
@show merrp(res.pred, ytest)
conf(res.pred, ytest).cnt   
```
""" 
clustplsqda(; kwargs...) = JchemoModel(clustplsqda, nothing, kwargs)

function clustplsqda(X, y; kwargs...)
    X = ensure_mat(X)
    y = ensure_vec(y)
    Q = eltype(X)
    par = recovkw(ParClustplsqda{Q}, kwargs).par 
    if par.nlvdis == 0
        fitm_emb = nothing
        csx = cscale(X; centrx = :none, scalx = par.scalx)
        zX = fscale(X, csx.scales)
    else
        prior = :unif  # assume unbalanced classes
        fitm_emb = plsrda(X, y; nlv = par.nlvdis, prior, scalx = par.scalx).fitm_emb
        zX = fitm_emb.T
    end
    if par.metric === :eucl
        distance = Distances.Euclidean()
    elseif par.metric === :mah
        distance = Distances.Mahalanobis(covm(zX))
    elseif par.metric === :cos
        distance = Jchemo.CosDist()
        zX .= Matrix(1 ./ rownorm(zX) .* zX) 
    end
    fitm_clust = kmeans(zX', par.nproto; 
        init = :kmpp,    # default
        maxiter = 5000, 
        display = :none,
        distance,
        rng = Random.MersenneTwister(par.seed)
        ) 
    ycla = string.(fitm_clust.assignments)
    fitm = Jchemo.clustyclaplsqda(X, y, ycla; nlvdis = par.nlvdis, metric = par.metric, 
        nlv = par.nlv, alpha = par.alpha, K = par.K, 
        kavg = par.kavg, h = par.h, criw = par.criw, squared = par.squared, 
        tolw = par.tolw, scalx = par.scalx) 
    Clustplsprobda(fitm, fitm_emb, fitm_clust, ycla, par)   
end

function predict(object::Clustplsprobda, X)
    Jchemo.predict(object.fitm, X) 
end



