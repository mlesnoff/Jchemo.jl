"""
    protoplsqda(; kwargs...)
    protoplsqda(X, y::AbstractVector{String}; kwargs...)
Averaging prototype PLSQDA models.
* `X` : X-data (n, p).
* `y` : Univariate class membership (n). Must be a vector of `String`.
Keyword arguments:
* `nlvdis` : Number of latent variables (LVs) to consider in the global PLS used for the dimension 
    reduction before computing the dissimilarities. If `nlvdis = 0`, there is no dimension reduction.
* `metric` : Type of dissimilarity used to select the neighbors and to compute the weights when averaging 
    the `kavg` prototype models. Possible values are (see function `getknn`): `:eucl` (Euclidean), `:mah` (Mahalanobis), 
    `:sam` (spectral angular distance), `:cos` (cosine distance), `:cor` (correlation distance).
* `nproto`: Nb. prototypes to define.
* `typsamp`: Type of sampling used in `X` to sample the prototypes. Possible values are: `:rand`, `:ks`. 
* `k`: Nb. observations considered for the neighborhood of each prototype (= prototype neighborhood).
* `centroid`: Boolean. If `true`, the prototype is defined by the mean of the neighborhood, 
    else (default) it is defined directely by the sampled observation.
* `nlv` : Maximum nb. latent variables (LVs) for each PLSR prototype model.
* `alpha` : Scalar (∈ [0, 1]) defining the continuum between QDA (`alpha = 0`) and LDA (`alpha = 1`).
* `K` : Nb. folds (segments) in the K-fold cross-validation. 
* `kavg` : Nb. prototype models whose predictions are averaged to compute the final prediction.
* `h` : A scalar defining the shape of the weight function used to average the prototype predictions. The weights are 
    computed by function `winvs`)Lower is h, sharper is the function. See function `winvs` for details (keyword arguments
    `criw` and `squared` of `winvs` can also be specified here).
* `scalx` : Symbol defining the X column scaling. Possible values are: `:none` (default), `:std` (uncorrected STD), 
    `:prt` (Pareto) and `:mad` (MAD). If not `:none`, (a) each column of the global `X` is scaled before 
    the computation of distances and the local model fitting.
* `seed` : Eventual seed for the `Random.MersenneTwister` generator used when `typsamp` = `:rand`. 

Function `protoplsqda` implements the same pipeline as function `protoplsr` except that PLS-QDA 
is used instead of PLSR (and the averaging is replaced by a weighted vote). See `protoplsr` for details.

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

nlvdis = 0 ; metric = :eucl
#nlvdis = 10 ; metric = :eucl
#nlvdis = 10 ; metric = :mah
#nlvdis = 0 ; metric = :cos
nproto = 200 ; k = 60
nlv = 15 ; alpha = .5
kavg = 10 ; h = 3.
model = protoplsqda(; nlvdis, metric, nproto, k, nlv, alpha, kavg, h, seed = 1234) ;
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
protoplsqda(; kwargs...) = JchemoModel(protoplsqda, nothing, kwargs)

function protoplsqda(X, y::AbstractVector{String}; kwargs...)
    X = ensure_mat(X)
    y = ensure_vec(y)
    n, p = size(X)
    Q = eltype(X) 
    prior = :unif   # assume unbalanced classes, overall and within each prototype
    par = recovkw(ParProtoplsqda{Q}, kwargs).par
    nlv = min(par.k, p, par.nlv)
    par.nlv = nlv
    # Selection of the nproto prototype centers
    if par.typsamp === :rand      
        s_proto = samprand(n, par.nproto; seed = par.seed).test
    elseif par.typsamp === :ks
        s_proto = sampks(X, par.nproto; metric = par.metric).test
    end
    # Compute the neighborhood of each prototype
    if par.nlvdis == 0
        fitm_emb = nothing
        csx = cscale(X; centrx = :none, scalx = par.scalx)
        zX = fscale(X, csx.scales)
        resnn = getknn(zX, vrow(X, s_proto); k = par.k, metric = par.metric)
    else
        fitm_emb = plsrda(X, y; nlv = par.nlvdis, prior, scalx = par.scalx).fitm_emb
        resnn = getknn(fitm_emb.T, transf(fitm_emb, vrow(X, s_proto)); k = par.k, 
            metric = par.metric)
    end
    # Will store the prototype centers (eventually redefined later by centroids)
    Xproto = similar(X, par.nproto, p)
    tabproto = list(DataFrame, par.nproto)
    # Prepare the optimization/fit/storage of the nproto prototype models 
    segm = segmkf(par.k, par.K; rep = 1, seed = par.seed)  # K-fold CV within each prototype neighborood (size k)    
    fitm = Array{Union{Nothing, Plsprobda}}(undef, par.nproto)
    #@inbounds for i in eachindex(s_proto) 
    Threads.@threads for i in eachindex(s_proto)
        vX = vrow(X, resnn.ind[i])
        vy = vrow(y, resnn.ind[i])
        # Eventually redefine the prototype centers
        if par.centroid          
            Xproto[i, :] .= colmean(vX)   
        else
            Xproto[i, :] .= vrow(X, s_proto[i])
        end
        # End
        tabproto[i] = tab(vy)
        if nro(tabproto[i]) > 1
            # Make CV on nlv only
            pars = mpar(prior = [prior], alpha = par.alpha, scalx = [par.scalx])
            model = plsqda()
            rescv = gridcv(model, vX, vy; segm, score = merrp, pars, nlv = 1:nlv).res
            vscor = rescv.y1
            u = findall(vscor .== minimum(vscor))[1]
            # Fit/store the optimized model
            fitm[i] = plsqda(vX, vy; nlv = rescv.nlv[u], prior = rescv.prior[u], alpha = rescv.alpha[u], 
                scalx = rescv.scalx[u])
        else 
            fitm[i] = nothing
        end
    end
    Protoplsprobda(fitm, fitm_emb, Xproto, tabproto, par) 
end

function predict(object::Protoplsprobda, X)
    X = ensure_mat(X)
    m = nro(X)
    Q = eltype(object.Xproto)
    nproto = object.par.nproto
    metric = object.par.metric
    kavg = min(object.par.kavg, nproto)  # nb prototype models to average
    h = object.par.h
    criw = object.par.criw
    squared = object.par.squared
    tolw = object.par.tolw
    # Compute the neighborhood of size kavg (inside dataset Xproto) of each new observation
    if isnothing(object.fitm_emb)
        if object.par.scalx != :none
            csx = cscale(object.Xproto; centrx = :none, scalx = object.par.scalx)
            X1 = fscale(object.Xproto, csx.scales)
            X2 = fscale(X, csx.scales)
            res = getknn(X1, X2; metric, k = kavg)
        else
            res = getknn(object.Xproto, X; metric, k = kavg)
        end
    else
        T = transf(object.fitm_emb, object.Xproto)
        res = getknn(T, transf(object.fitm_emb, X); metric, k = kavg) 
    end
    listnn = res.ind
    # Compute the predictions
    listw = list(AbstractVector{Q}, m)
    zpred = Array{String}(undef, m, kavg)
    pred = similar(zpred, m, 1)
    #@inbounds for i in eachindex(listnn)
    Threads.@threads for i in eachindex(listnn)  
        s = listnn[i]
        w = winvs(res.d[i]; h, criw, squared)
        @. w[w < tolw] = tolw  # same as in lwplsr
        w ./= sum(w)
        # Prediction for each prototype model
        @inbounds for j in eachindex(s)
            if isnothing(object.fitm[s[j]])
                lev = object.tabproto[s[j]].lev[1]
                zpred[i, j] = lev
            else
                zpred[i, j] = predict(object.fitm[s[j]], vrow(X, i:i)).pred[1]
            end
        end
        # End 
        pred[i, 1] = findmaxcla(zpred[i, :], w)
        listw[i] = w 
    end
    (pred = pred, listnn, listd = res.d, listw = listw)
end



