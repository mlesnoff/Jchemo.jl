"""
    clustplsr(; kwargs...)
    clustplsr(X, Y; kwargs...)
Clustered PLSR.
* `X` : X-data (n, p).
* `Y` : Y-data (n, q).
Keyword arguments:
* `nlvdis` : Number of latent variables (LVs) to consider in the global PLS used for the dimension 
    reduction before computing the dissimilarities. If `nlvdis = 0`, there is no dimension reduction.
* `metric` : Type of dissimilarity used to build the clusters (kmeans) and to compute the weights when averaging 
    the `kavg` prototype models. Possible values are (see function `getknn`): `:eucl` (Euclidean), `:mah` (Mahalanobis), 
    `:sam` (spectral angular distance), `:cos` (cosine distance), `:cor` (correlation distance).
* `nproto`: Nb. clusters (prototypes) to define.
* `nlv` : Maximum nb. latent variables (LVs) for each prototype model.
* `K` : Nb. folds (segments) in the K-fold cross-validation. 
* `kavg` : Nb. prototype models whose predictions are averaged to compute the final prediction.
* `h` : A scalar defining the shape of the weight function used to average the prototype predictions. The weights are 
    computed by function `winvs`). Lower is h, sharper is the function. See function `winvs` for details (keyword arguments
    `criw` and `squared` of `winvs` can also be specified here).
* `scalx` : Symbol defining the X column scaling. Possible values are: `:none` (default), `:std` (uncorrected STD), 
    `:prt` (Pareto) and `:mad` (MAD). If not `:none`, (a) each column of the global `X` is scaled before 
    the computation of distances and the local model fitting.
* `scaly` : Same as `scalx` for `Y`.
* `seed` : Eventual seed for the `Random.MersenneTwister` generator used to initialize the kmeans algorithm. 

Function `clustplsr` implements an averaging of prototype PLSR models, where prototypes are defined as mutually 
exclusive clusters (in this function, the clusters are defined using kmeans).

*Distance computations*
* In the actual version of the function, the dissimilarities between observations are computed on the original X-data or 
or on global PLS scores computed from (`X`, `Y`). This is managed by argument `nlvdis`. 
* Argument `metric` defines the type of dissimilarity used.

*Model fitting*
* A number of `nproto` clusters (mutually exclusive) are built by kmeans. Each class centroid defines a 'prototype'. 
    The set of `nproto` clusters is assumed to represent the data heterogeneity (diversity of application domains 
    present in the data).
* On each cluster, a PLSR is optimized using a K-fold cross-validation and stored. This defines the prototype model.

*Prediction*
* Each new observation to predict is assigned to its `kavg` nearest prototypes.
* The final prediction is computed by a weighted average of the `kavg` predictions of the corresponding 
    prototype models. The weighting is computed from the distances between the new observation 
    and the `kavg` prototype centers (function `winvs`). The weights decrease with the distance 
    (decreasing weighting function). If **`kavg = 1`**, only one prototype model is used (the closest) 
    and there is no averaging.

The kmeans step is implemented with package `Clustering.jl` (https://github.com/JuliaStats/Clustering.jl).

Notes: This pipeline is still under construction, some details could change in the future.

# Examples
```julia
using Jchemo, JchemoData, JLD2, CairoMakie
path_jdat = dirname(dirname(pathof(JchemoData)))
db = joinpath(path_jdat, "data/cassav.jld2") 
@load db dat
@names dat
X = dat.X 
y = dat.Y.tbc
year = dat.Y.year
tab(year)
s = year .<= 2012
Xtrain = X[s, :]
ytrain = y[s]
Xtest = rmrow(X, s)
ytest = rmrow(y, s)

nlvdis = 0 ; metric = :eucl 
#nlvdis = 15 ; metric = :mah 
nproto = 3
nlv = 17
kavg = 1
model = clustplsr(; nlvdis, metric, nproto, nlv, kavg, seed = 1234) ; 
#model = clustplsr(; nlvdis, metric, nproto, nlv, kavg, scalx = :std, seed = 1234) ; 
fit!(model, Xtrain, ytrain)
@names model
@names model.fitm 
@names fitm = model.fitm
tab(fitm.ycla)
@names fitm.fitm
fitm.fitm.coefs

res = predict(model, Xtest) ; 
@names res 
@head res.pred
@show rmsep(res.pred, ytest)
plotxy(res.pred, ytest; color = (:red, .5), bisect = true, xlabel = "Prediction",  
    ylabel = "Observed").f    
```
""" 
clustplsr(; kwargs...) = JchemoModel(clustplsr, nothing, kwargs)

function clustplsr(X, Y; kwargs...)
    X = ensure_mat(X)
    Y = ensure_mat(Y)
    Q = eltype(X)
    par = recovkw(ParClustplsr{Q}, kwargs).par 
    if par.nlvdis == 0
        fitm_emb = nothing
        csx = cscale(X; centrx = :none, scalx = par.scalx)
        zX = fscale(X, csx.scales)
    else
        fitm_emb = plskern(X, Y; nlv = par.nlvdis, scalx = par.scalx, scaly = par.scaly)
        zX = fitm_emb.T
    end
    if par.metric == :eucl
        distance = Distances.Euclidean()
    elseif par.metric == :mah
        distance = Distances.Mahalanobis(covm(zX))
    elseif par.metric == :cos
        distance = Jchemo.CosDist()
    elseif par.metric == :sam
        distance = Jchemo.SamDist()
    elseif par.metric == :cor 
        distance = Jchemo.CorDist()
    #elseif par.metric == :was
    #    distance =  Jchemo.CorDist_b() # Jchemo.WasDist()
    end
    fitm_clust = kmeans(zX', par.nproto; 
        init = :kmpp,    # default
        maxiter = 5000, 
        display = :none,
        distance,
        rng = Random.MersenneTwister(par.seed)
        ) 
    ycla = string.(fitm_clust.assignments)
    fitm = Jchemo.protoyclaplsr(X, Y, ycla; metric = par.metric, nlv = par.nlv, K = par.K,
        kavg = par.kavg, h = par.h, criw = par.criw, squared = par.squared, tolw = par.tolw, 
        scalx = par.scalx, scaly = par.scaly) 
    Clustplsr(fitm, fitm_emb, fitm_clust, ycla, par)   
end

function predict(object::Clustplsr, X)
    Jchemo.predict(object.fitm, X) 
end



