"""
    mwplsqda(; kwargs...)
    mwplsqda(X, y, group::Union{Nothing, Vector{String}} = nothing; kwargs...)
    mwplsqda(X::AbstractMatrix{Q}, y::AbstractVector{String}, weights::ProbabilityWeights{Q},
        group::Union{Nothing, Vector{String}}; kwargs...) where {Q<:Float}
Moving window PLS-QDA (MWPLS-QDA).
* `X` : X-data (n, p).
* `y` : Univariate class membership (n). Must be a vector of `String`.
* `group` : A vector (n) defining groups (batches) of observations. Must be a vector of `String`.
* `weights` : Weights (n) of the observations. Must be of type `ProbabilityWeights` (see e.g., function `pweight`).
Keyword arguments:
* `npoint` : Total number of points in the sliding window (must be odd).
* `K` : Number of folds in the K-fold cross validation used to select the nb. LVs for each window. 
* `rep` : Number of repetitions of the K-fold cross validation (CV) used to select the nb. LVs for each window.
* `h` : A scalar defining the shape of the weight function computed by function `winvs`. Lower is h, 
    sharper is the function. See function `winvs` for details. 
* `score` : Function computing the error rate (to minimize) in the CV (by default, `score = errp`).
* `nlv` : Maximum nb. of latent variables (LVs) to consider in each PLS model.
* `prior` : Type of prior probabilities for class membership. Possible values are: `:prop` (proportionnal), 
    `:unif` (uniform).
* `alpha` : Scalar (∈ [0, 1]) defining the continuum between QDA (`alpha = 0`) and LDA (`alpha = 1`).
* `scalx` : Symbol defining the column scaling of `X`. Possible values are: `:none` (default), 
    `:std` (uncorrected STD), `:prt` (Pareto), and `:mad` (MAD).

The function implements a moving (i.e., sliding) window PLS discrimination by QDA.

See function `mwplsr` for details. The principle is the same except that a PLS-QDA is run instead
of a PLSR. The final class prediction is the weighted vote computed over the windows. 

# Examples
```julia
using Jchemo, JchemoData, JLD2, CairoMakie
path_jdat = dirname(dirname(pathof(JchemoData)))
db = joinpath(path_jdat, "data/forages2.jld2")
@load db dat
@names dat
X = dat.X
Y = dat.Y
n = nro(X) 
s = Bool.(Y.test)
Xtrain = rmrow(X, s)
ytrain = rmrow(Y.typ, s)
Xtest = X[s, :]
ytest = Y.typ[s]
wlst = names(X)
wl = parse.(eltype(X[1, 1]), wlst) 
ntrain = nro(Xtrain)
ntest = nro(Xtest)
(ntot = n, ntrain, ntest)
tab(ytrain)
tab(ytest)

h = 1.
#h = .2       # sharper
alpha = [.01, .8] 
model = mwplsqda(; npoint = 31, rep = 1, h, alpha)
fit!(model, Xtrain, ytrain) 
@names fitm = model.fitm  
@head fitm.window            # range of each window 
@head centrw = fitm.centrw   # central point of each window

@head rescv = fitm.rescv     # Parameters selected for each window
tab(rescv.nlv) 

@head w_emb = fitm.w_emb     # model weight for each window
@head vi = fitm.vi           # variable importances

res = predict(fitm, Xtest) ;
@names res 
@head pred = res.pred        # final predictions (weighted averages over the windiows)
size(res.predw)              # predictions for each window

@show errp(pred, ytest) 
conf(pred, ytest).pct

xticks = collect(wl[1]:100:(wl[end]))
f, ax = plotxy(wl[centrw], rescv.scor_tot; size = (800, 300), xticks, xlabel = "Window center (nm)", ylabel = "ERRP-CV")
lines!(wl[centrw], rescv.scor_tot; linewidth = .5)
f 

xticks = collect(wl[1]:100:(wl[end]))
f, ax = plotxy(wl[centrw], w_emb; size = (800, 300), xticks, xlabel = "Window center (nm)", ylabel = "Model weight")
lines!(wl[centrw], w_emb; linewidth = .5)
f 

xticks = collect(wl[1]:100:(wl[end]))
f, ax = plotxy(wl, vi; size = (800, 300), xticks, xlabel = "Wavelength (nm)", ylabel = "Variable importance")
lines!(wl, vi; linewidth = .5)
f 
```
"""
mwplsqda(; kwargs...) = JchemoModel(mwplsqda, nothing, kwargs)

function mwplsqda(X, y, group::Union{Nothing, Vector{String}} = nothing; kwargs...)
    X = ensure_mat(X)
    y = ensure_vec(y)
    weights = pweight(ones(eltype(X), nro(X)))
    mwplsqda(X, y, weights, group; kwargs...)
end

function mwplsqda(X::AbstractMatrix{Q}, y::AbstractVector{String}, weights::ProbabilityWeights{Q},
        group::Union{Nothing, Vector{String}}; kwargs...) where {Q<:Float}
    n, p = size(X)       
    par = recovkw(ParMwplsqda{Q}, kwargs).par
    @assert isodd(par.npoint) && par.npoint >= 1 "Argument 'npoint' must be an odd integer >= 1."
    nhwindow = Int((par.npoint - 1) / 2)  # half window
    rangetot = (nhwindow + 1):(p - nhwindow)
    centrw = collect(rangetot)
    nw = length(rangetot)
    window = list(UnitRange{Int}, nw)
    vrescv = list(DataFrameRow, nw)
    scor_emb = list(Q, nw)
    fitm_emb = list(Plsprobda, nw)
    j = 1   
    @inbounds for i in rangetot                     # run for each window 'j'
        window[j] = (i - nhwindow):(i + nhwindow)   # window 'j'
        vX = vcol(X, window[j])
        # Cross-validate (only nlv) to select the model
        if isnothing(group) 
            segm = segmkf(n, par.K; rep = par.rep)
        else
            segm = segmkf(group, par.K; rep = par.rep)
        end
        nlv = 1:par.nlv
        prior = isa(par.alpha, Vector{Symbol}) ? par.prior : [par.prior]        
        scalx = isa(par.scalx, Vector{Symbol}) ? par.scalx : [par.scalx]
        pars = mpar(alpha = par.alpha, prior = prior, scalx = scalx)
        model = plsqda()
        res = gridcv(model, vX, y; segm, score = par.score, nlv, pars).res
        u = first(findall(res.y1 .== minimum(res.y1))) 
        vrescv[j] = res[u, :] 
        scor_emb[j] = res.y1[u]
        # Fit the selected model        
        fitm_emb[j] = plsqda(vX, y, weights; nlv = res.nlv[u], alpha = res.alpha[u],
            prior = res.prior[u], scalx = res.scalx[u])
        j = j + 1
    end
    rescv = reduce(vcat, DataFrame.(vrescv))
    rescv.scor_tot = scor_emb  # for homogeneity in outputs with mwplsr
    # Model weights
    scor_min = minimum(scor_emb)
    d_emb = scor_emb .- scor_min   # model performance discrepancy
    criw = 3. ; squared = false
    w_emb = winvs(d_emb; h = par.h, criw, squared)
    wtot = sum(w_emb)
    @. w_emb /= wtot                # sum(w_emb) = 1
    # Variable importance 
    V = -ones(Q, nw, p)
    @inbounds for i in eachindex(fitm_emb)
        V[i, window[i]] .= w_emb[i]
    end
    vi = similar(X, p)
    @inbounds for j in axes(V, 2)
        v = vcol(V, j)
        vi[j] = meanv(v[v .> -1])
    end
    Mwplsqda(fitm_emb, d_emb, w_emb, rescv, vi, window, centrw) 
end

function predict(object::Mwplsqda, X)
    X = ensure_mat(X)
    m = nro(X)
    nw = length(object.fitm_emb)
    predw = Array{String, 2}(undef, m, nw)
    #pred = Array{String, 2}(undef, m, 1)
    @inbounds for j in eachindex(object.fitm_emb)
        predw[:, j] = predict(object.fitm_emb[j], vcol(X, object.window[j])).pred
    end
    pred = reshape([findmaxcla(predw[i, :], object.w_emb) for i in axes(predw, 1)], m, 1)
    (pred = pred, predw)
end


