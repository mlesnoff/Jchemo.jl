"""
    mwplsr(; kwargs...)
    mwplsr(X, Y, group::Union{Nothing, Vector{String}} = nothing; kwargs...)
    mwplsr(X::AbstractMatrix{Q}, Y::AbstractMatrix{Q}, weights::ProbabilityWeights{Q},
        group::Union{Nothing, Vector{String}}; kwargs...) where {Q<:Float}
Moving window PLSR (MWPLSR).
* `X` : X-data (n, p).
* `Y` : Y-data (n, q).
* `group` : A vector (n) defining groups (batches) of observations. Must be a vector of `String`.
* `weights` : Weights (n) of the observations. Must be of type `ProbabilityWeights` (see e.g., function `pweight`).
Keyword arguments:
* `npoint` : Total number of points in the sliding window (must be odd).
* `K` : Number of folds in the K-fold cross validation used to select the nb. LVs for each window. 
* `rep` : Number of repetitions of the K-fold cross validation (CV) used to select the nb. LVs for each window.
* `h` : A scalar defining the shape of the weight function computed by function `winvs`. Lower is h, 
    sharper is the function. See function `winvs` for details. 
* `score` : Function computing the error rate (to minimize) in the CV (by default, `score = rmsep`).
* `nlv` : Maximum nb. of latent variables (LVs) to consider in each PLS model.
* `scalx` : Symbol defining the column scaling of `X`. Possible values are: `:none` (default), 
    `:std` (uncorrected STD), `:prt` (Pareto), and `:mad` (MAD).
* `scaly` : Same as `scalx` for `Y`.

The function implements a moving (i.e., sliding) window PLS regression (Mwpls).
    
If `group` is used: for the cross-validation (see step-2 below), the function samples groups 
of observations instead of single observations. Such a group-sampling is required when the data are structured 
by groups and when the response to predict is correlated within groups. This prevents underestimation 
of the generalization error.
    
The principle is as follows.

1) The full range of the X-columns is divided into sliding windows of `npoint` columns. The center of each 
    window is moved of one column from the previous window. Assume that the total number of windows is 'k'. 

2) For each window:
    
    * A repeated K-fold cross validation is run for a Plsr between 0:`nlv` on the training observations
        (for the considered window), and the model showing the minimum RMSEP-CV (average over the `rep`
         replications) is selected and stored. 
    
    * The new observations are predicted from the selected model re-fitted on all the training 
        observations (for the considered window). The predictions are stored.
         
3) A performance discrepancy is computed for each of the k selected models. Let A be the minumum RMSEP-CV 
    observed between the k models, then:
    * discr(model 'i') = RMSEP-CV(model 'i') - A ; i = 1:k
    Then, a weight is computed for each model 'i' using a parameterized decreasing weighting function
    (function `winvs`). This returns a vector of model weights of length k, `w_emb`.   

4) The final prediction for an observation is the weighted (`w_emb`) average of the k predictions
    for this observation. 
    
5) The variable (`X` column) importance (`vi`) is the simple average of the model weights of all the models 
    (within the k models) that used this variable.  

This pipeline is different from the 'Mwplsr' pipeline of Jiang et al 2002 (seminal article)
and the 'Sepa-Mwplsr' pipeline of Yang et al. 2020 that both use training residual sums of squares
of Plsr models to identify important areas and have different ways to compute the final predictions. 

# References

Jiang, J.-H., Berry, R.J., Siesler, H.W., Ozaki, Y., 2002. Wavelength Interval Selection 
in Multicomponent Spectral Analysis by Moving Window Partial Least-Squares Regression with Applications 
to Mid-Infrared and Near-Infrared Spectroscopic Data. Anal. Chem. 74, 3555–3565. 
https://doi.org/10.1021/ac011177u 

Yang, W., Wang, W., Zhang, R., Zhang, F., Xiong, Y., Wu, T., Chen, W., Du, Y., 2020. A Modified Moving-Window
Partial Least-Squares Method by Coupling with Sampling Error Profile Analysis for Variable Selection 
in Near-Infrared Spectral Analysis. ANAL. SCI. 36, 303–309. 
https://doi.org/10.2116/analsci.19P283

# Examples
```julia
using Jchemo, JchemoData, DataFrames, JLD2, CairoMakie
mypath = dirname(dirname(pathof(JchemoData)))
db = joinpath(mypath, "data", "tecator.jld2") 
@load db dat
@names dat
X = dat.X
Y = dat.Y 
wlst = names(X)
wl = parse.(Float64, wlst) 
ntot, p = size(X)
typ = Y.typ
namy = names(Y)[1:3]
plotsp(X, wl; xlabel = "Wavelength (nm)", ylabel = "Absorbance").f

s = typ .== "train"
Xtrain = X[s, :]
Ytrain = Y[s, namy]
Xtest = rmrow(X, s)
Ytest = rmrow(Y[:, namy], s)
ntrain = nro(Xtrain)
ntest = nro(Xtest)
ntot = ntrain + ntest
(ntot = ntot, ntrain, ntest)

# Work on the j-th y-variable 
j = 2
nam = namy[j]
ytrain = Ytrain[:, nam]
ytest = Ytest[:, nam]
###### End

h = 1.
#h = .2   # sharper
model = mwplsr(; h)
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

@show rmsep(pred, ytest) 
plotxy(pred, ytest; color = (:red, .5), bisect = true, xlabel = "Prediction",
    ylabel = "Observed").f

xticks = collect(wl[1]:15:(wl[end]))
f, ax = plotxy(wl[centrw], rescv.scor_tot; size = (800, 300), xticks, xlabel = "Window center (nm)", ylabel = "RMSEP-CV")
lines!(wl[centrw], rescv.scor_tot; linewidth = .5)
f 

xticks = collect(wl[1]:15:(wl[end]))
f, ax = plotxy(wl[centrw], w_emb; size = (800, 300), xticks, xlabel = "Window center (nm)", ylabel = "Model weight")
lines!(wl[centrw], w_emb; linewidth = .5)
f 

xticks = collect(wl[1]:15:(wl[end]))
f, ax = plotxy(wl, vi; size = (800, 300), xticks, xlabel = "Wavelength (nm)", ylabel = "Variable importance")
lines!(wl, vi; linewidth = .5)
f 
```
"""
mwplsr(; kwargs...) = JchemoModel(mwplsr, nothing, kwargs)

function mwplsr(X, Y, group::Union{Nothing, Vector{String}} = nothing; kwargs...)
    X = ensure_mat(X)
    Y = ensure_mat(Y)
    weights = pweight(ones(eltype(X), nro(X)))
    mwplsr(X, Y, weights, group; kwargs...)
end

function mwplsr(X::AbstractMatrix{Q}, Y::AbstractMatrix{Q}, weights::ProbabilityWeights{Q},
    group::Union{Nothing, Vector{String}}; kwargs...) where {Q<:Float}
    n, p = size(X)
    q = nco(Y)                    
    par = recovkw(ParMwplsr, kwargs).par
    @assert isodd(par.npoint) && par.npoint >= 1 "Argument 'npoint' must be an odd integer >= 1."
    nhwindow = Int((par.npoint - 1) / 2)  # half window
    rangetot = (nhwindow + 1):(p - nhwindow)
    centrw = collect(rangetot)
    nw = length(rangetot)
    window = list(UnitRange{Int}, nw)
    vrescv = list(DataFrameRow, nw)
    scor_emb = list(Q, nw)
    fitm_emb = list(Plsr, nw)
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
        nlv = 0:par.nlv
        scalx = isa(par.scalx, Vector{Symbol}) ? par.scalx : [par.scalx]
        scaly = isa(par.scaly, Vector{Symbol}) ? par.scaly : [par.scaly]
        pars = mpar(scalx = scalx, scaly = scaly)
        model = plskern()
        res = gridcv(model, vX, Y; segm, score = par.score, nlv, pars).res
        if q == 1
            vscor = res.y1
        else
            s = nco(res)
            A = Matrix(res[:, (s - q + 1):end])
            vscor = sqrt.(rowsum(A.^2))
        end
        u = first(findall(vscor .== minimum(vscor)))
        vrescv[j] = res[u, :] 
        scor_emb[j] = vscor[u]
        # Fit the selected model        
        fitm_emb[j] = plskern(vX, Y, weights; nlv = res.nlv[u], scalx = res.scalx[u],
            scaly = res.scaly[u])
        j = j + 1
    end
    rescv = reduce(vcat, DataFrame.(vrescv))
    rescv.scor_tot = scor_emb 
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
    Mwplsr(fitm_emb, d_emb, w_emb, rescv, vi, window, centrw) #, scor_emb
end

function predict(object::Mwplsr, X)
    X = ensure_mat(X)
    Q = eltype(X)
    m = nro(X)
    q = length(object.fitm_emb[1].csy.centers) 
    nw = length(object.fitm_emb)
    predw = similar(X, m, q, nw)
    pred = zeros(Q, m, q)
    @inbounds for i in eachindex(object.fitm_emb)
        predw[:, :, i] = predict(object.fitm_emb[i], vcol(X, object.window[i])).pred
        pred = pred + object.w_emb[i] * predw[:, :, i] 
    end
    (pred = pred, predw)
end


