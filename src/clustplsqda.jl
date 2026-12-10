Base.@kwdef mutable struct ParClustprobda{Q<:Float} 
    nlvdis::Int = 0    # To do                         
    metric::Symbol = :eucl  
    nproto::Int = 2
    nlv::Int = 1
    alpha::Q = .0
    K::Int = 5   
    kavg::Int = 1                              
    h::Q = Inf                        
    criw::Q = 4.                       
    squared::Bool = false                   
    tolw::Q = 1e-4                    
    scalx::Symbol = :none  
    seed::Union{Nothing, Int} = nothing
end

struct Clustprobda
    fitm::Protoyclaprobda
    fitm_emb::Union{Nothing, Plsr}
    fitm_clust::Clustering.KmeansResult
    ycla::Vector{String}
    par::ParClustprobda
end
    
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
    `:sam` (spectral angular distance), `:cos` (cosine distance), `:cor` (correlation distance).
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
model = clustplsqda(; nlvdis, metric, nproto, nlv, kavg, seed = 1234) ; 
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
clustplsqda(; kwargs...) = JchemoModel(clustplsqda, nothing, kwargs)

function clustplsqda(X, y; kwargs...)
    X = ensure_mat(X)
    y = ensure_vec(y)
    Q = eltype(X)
    par = recovkw(ParClustprobda{Q}, kwargs).par 
    if par.nlvdis == 0
        fitm_emb = nothing
        csx = cscale(X; centrx = :none, scalx = par.scalx)
        zX = fscale(X, csx.scales)
    else
        fitm_emb = plsrda(X, y; nlv = par.nlvdis, prior = par.prior, scalx = par.scalx).fitm_emb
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
    fitm = Jchemo.protoyclaplsqda(
        X, y, ycla; 
        metric = par.metric, nlv = par.nlv, alpha = par.alpha, 
        K = par.K, kavg = par.kavg, h = par.h, criw = par.criw, 
        squared = par.squared, tolw = par.tolw, scalx = par.scalx
        ) 
    Clustprobda(fitm, fitm_emb, fitm_clust, ycla, par)   
end

function predict(object::Clustprobda, X)
    Jchemo.predict(object.fitm, X) 
end



