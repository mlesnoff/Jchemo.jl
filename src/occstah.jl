"""
    occstah(; kwargs...)
    occstah(X; kwargs...)
One-class classification (OCC) using the Stahel-Donoho outlierness.
* `fitm` : The preliminary model (e.g., object `fitm` returned by function `pcasvd`) that was fitted on 
    the training data assumed to represent the reference (= target) class.
* `X` : Training X-data (n, p) on which was fitted model `fitm`.
Keyword arguments:
* `nlv` : Nb. random directions on which `X` is projected. 
* `typcut` : Type of cutoff for outlierness `d`. Possible values are: `:mad`, `:q`. See Thereafter.
* `cri` : When `typcut` = `:mad`, a constant. See thereafter.
* `alpha` : When `typcut` = `:q`, a risk-I level. See thereafter.
* `scalx` : Boolean. If `true`, each column of `X` is scaled such as in function `outstah`.
* `seed` : Eventual seed for the `Random.MersenneTwister` generator used when simulating
    random projection directions. 

OCC using outlierness `d` as defined in function `outstah`.

The directions used for projections are simulated by random binary (0/1) values. 

See function `occsd` for details on the types of cutoffs (`typcut`) and the outputs.

# Examples
```julia
using Jchemo, JchemoData, JLD2, DataFrames
using GLMakie, CairoMakie
path_jdat = dirname(dirname(pathof(JchemoData)))
db = joinpath(path_jdat, "data/challenge2018.jld2") 
@load db dat
@names dat
X = dat.X    
Y = dat.Y
wlst = names(X) 
wl = parse.(Float64, wlst) 
model = savgol(npoint = 21, deriv = 2, degree = 3)
fit!(model, X) 
Xp = transf(model, X) 
s = Bool.(Y.test)
Xtrain = rmrow(Xp, s)
Ytrain = rmrow(Y, s)
yclatrain = Ytrain.typ
Xtest = Xp[s, :]
Ytest = Y[s, :]
yclatest = Ytest.typ 

#### Build the data used in the present example
# "EHH" = Training reference class (= target = 'in')
s = yclatrain .== "EHH"
Xtrain_ref = Xtrain[s, :]    
ntrain_ref = nro(Xtrain_ref)
# New reference observations ("EHH") to be predicted ==> should be predicted 'in'
s = yclatest .== "EHH"
Xnew_ref = Xtest[s, :] 
nnew_ref = nro(Xnew_ref)
# New observations 'out' ("PEE") to be predicted ==> should be predicted 'out'
s = yclatest .== "PEE"
Xnew_out = Xtest[s, :] 
nnew_out = nro(Xnew_out)
# Required to compute classification error rates (define the final class variable)
ntot = ntrain_ref + nnew_ref + nnew_out
(ntot = ntot, ntrain_ref, nnew_ref, nnew_out)
yref = fill("in", ntrain_ref)
ynew_ref = fill("in", nnew_ref)
ynew_out = fill("out", nnew_out)

#### Preliminary data description
# Fit a preliminary Pca model on the training reference data
nlv = 15
model = pcasvd(; nlv) 
#model = pcaout(; nlv) 
fit!(model, Xtrain_ref) 
fitm = model.fitm ;
res = summary(model, Xtrain_ref).explvarx 
plotgrid(res.nlv, res.pvar; step = 2, xlabel = "Nb. LVs", ylabel = "% Variance explained").f
Ttrain_ref = fitm.T
# Project the test observations in the fitted score space
Tnew_ref = transf(model, Xnew_ref)
Tnew_out = transf(model, Xnew_out)
#GLMakie.activate!()   # requires GLMakie
T = vcat(Ttrain_ref, Tnew_ref, Tnew_out)
group = vcat(fill("1-Train_ref", ntrain_ref), fill("2-New_ref", nnew_ref), fill("3-New_out", nnew_out))
lev = mlev(group)
tsp = .5 ; color = [(:orange, tsp), (:green, tsp), (:purple, tsp)]
i = 1
plotxyz(T[:, i], T[:, i + 1], T[:, i + 2], group; color, leg_title = "Type of obs.", 
    xlabel = string("PC", i), ylabel = string("PC", i + 1), zlabel = string("PC", i + 2)).f
#### End

#### Fit the Occ model
model = occstah(; nlv = 5000, cri = 2., scalx = :std)
#model = occstah(; nlv = 5000, cri = 2., scalx = :std, seed = 1234)
fit!(model, Xtrain_ref)
@names model 
@names fitm = model.fitm  
@head dtrain_ref = fitm.d
cutoff_d = fitm.cutoff_d

d = dtrain_ref.d
s = d .> cutoff_d
tsp = .4 ; color = (:orange, tsp)
f, ax = plotxy(1:ntrain_ref, d; color, size = (500, 300), title = "Train_ref",  
    xlabel = "Observation index", ylabel = "Outlierness")
hlines!(ax, cutoff_d; color = :grey, linestyle = :dot, label = "Cutoff")
scatter!(ax, (1:ntrain_ref)[s], d[s]; color = color[1], label = "Extreme")
f[1, 2] = Legend(f, ax, ""; framevisible = false)
f

f = Figure(size = (450, 300)) 
ax = Axis(f[1, 1]; xticks = ([0], [""]), title = "Train_ref", 
    xlabel = "", ylabel = "Outlierness") 
rainclouds!(ax, fill(1, ntrain_ref), d; clouds = hist, jitter_width = .1, color, markersize = 10)
hlines!(ax, cutoff_d; color = :grey, linestyle = :dash, label = "Cutoff")
Legend(f[1, 2], ax, ""; nbanks = 1, rowgap = 10, framevisible = false)
f

#### Predict the new observations 'ref'
res = predict(model, Xnew_ref) ;
@names res
@head pred = res.pred
@head dnew_ref = res.d
tab(pred)
errp(pred, ynew_ref)
conf(pred, ynew_ref).cnt

#### Predict the new observations 'out'
res = predict(model, Xnew_out) ;
@names res
@head pred = res.pred
@head dnew_out = res.d
tab(pred)
errp(pred, ynew_out)
conf(pred, ynew_out).cnt

d = vcat(dtrain_ref.d, dnew_ref.d, dnew_out.d)
group = vcat(fill("1-Train_ref", ntrain_ref), fill("2-New_ref", nnew_ref), fill("3-New_out", nnew_out))
lev = mlev(group)
tsp = .5 ; color = [(:orange, tsp), (:green, tsp), (:purple, tsp)]
f, ax = plotxy(1:length(d), d, group; color, size = (500, 300), leg = false, 
    xlabel = "Observation index", ylabel = "Outlierness")
hlines!(ax, cutoff_d; color = :grey, linestyle = :dot, label = "Cutoff")
f[1, 2] = Legend(f, ax, "Type of obs."; framevisible = false)
f

d = vcat(dtrain_ref.d, dnew_ref.d, dnew_out.d)
tsp = .5 ; color = [(:orange, tsp), (:green, tsp), (:purple, tsp)]
groupnum = vcat(fill(1, ntrain_ref), fill(2, nnew_ref), fill(3, nnew_out))
cols = vcat(fill(color[1], ntrain_ref), fill(color[2], nnew_ref), fill(color[3], nnew_out))
f = Figure(size = (600, 300))
ax = Axis(f[1, 1]; xticks = (1:3, lev), xlabel = "", ylabel = "Outlierness") 
rainclouds!(ax, groupnum, d; clouds = hist, jitter_width = .1, color = cols, markersize = 10)
hlines!(ax, cutoff_d; color = :grey, linestyle = :dash, linewidth = 1, label = "Cutoff")
Legend(f[1, 2], ax, ""; nbanks = 1, rowgap = 10, framevisible = false)
f
```
""" 
occstah(; kwargs...) = JchemoModel(occstah, nothing, kwargs)

function occstah(X; kwargs...)
    X = ensure_mat(X)
    p = nco(X)    
    Q = eltype(X)
    par = recovkw(ParOccstah{Q}, kwargs).par 
    @assert in(par.typcut, [:mad, :q]) "Argument 'typcut' must be :mad or :q."
    @assert 0 <= par.alpha <= 1 "Argument 'alpha' must ∈ [0, 1]."
    V = rand(MersenneTwister(par.seed), Q.(0:1), p, par.nlv)
    res = outstah(X, V; scalx = par.scalx)
    d = res.d
    if par.typcut === :mad
        cutoff_d = median(d) + par.cri * madv(d)
    elseif par.typcut === :q
        cutoff_d = quantile(d, 1 - par.alpha)
    end
    e_cdf = StatsBase.ecdf(d)
    d = DataFrame(
        d = d, 
        dstand_cut = d / cutoff_d, 
        pval_d = pval(e_cdf, d)
        )
    Occstah(d, e_cdf, cutoff_d, res, V, par)
end

"""
    predict(object::Occstah, X)
Compute predictions from a fitted model.
* `object` : The fitted model.
* `X` : X-data for which predictions are computed.
""" 
function predict(object::Occstah, X)
    vX = copy(ensure_mat(X))  # for fscale!
    m = nro(vX)
    res = object.res_stah
    fscale!(vX, res.csx.scales)
    T = vX * object.V
    fcscale!(T, res.mu, res.sigma)
    T .= abs.(T)
    d = similar(T, m)
    @inbounds for i in eachindex(d)
        d[i] = maximum(vrow(T, i))
    end
    d = DataFrame(
        d = d, 
        dstand_cut = d / object.cutoff_d, 
        pval_d = pval(object.e_cdf, d)
        )
    pred = [if d.dstand_cut[i] <= 1 "in" else "out" end for i in eachindex(d.d)]
    pred = reshape(pred, m, 1)
    (pred = pred, d)
end

