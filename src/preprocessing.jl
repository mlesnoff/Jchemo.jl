"""
    detrend_pol(; kwargs...)
    detrend_pol(X; kwargs...)
Baseline correction of each row of X-data by polynomial linear regression.
* `X` : X-data (n, p).
Keyword arguments:
* `degree` : Degree of the polynom.

De-trend transformation: the function fits a baseline by polynomial regression for each observation 
and returns the residuals (= signals corrected from the baseline).

# Examples
```julia
using Jchemo, JchemoData, JLD2, CairoMakie
path_jdat = dirname(dirname(pathof(JchemoData)))
db = joinpath(path_jdat, "data/cassav.jld2") 
@load db dat
@names dat
X = dat.X
year = dat.Y.year
s = year .<= 2012
Xtrain = X[s, :]
Xtest = rmrow(X, s)
wlst = names(dat.X)
wl = parse.(Float64, wlst)
plotsp(X, wl; nsamp = 20).f

model = detrend_pol(degree = 2)
fit!(model, Xtrain)
Xptrain = transf(model, Xtrain)
Xptest = transf(model, Xtest)
plotsp(Xptrain, wl).f
plotsp(Xptest, wl).f

# Example on 1 spectrum
i = 2
zX = Matrix(X)[i:i, :]
model = detrend_pol(degree = 1)
fit!(model, zX)
zXc = transf(model, zX)   # = corrected spectrum 
B = zX - zXc              # = estimated baseline
f, ax = plotsp(zX, wl)
lines!(wl, vec(B); color = :blue)
lines!(wl, vec(zXc); color = :black)
f
```
""" 
detrend_pol(; kwargs...) = JchemoModel(detrend_pol, nothing, kwargs)

function detrend_pol(X; kwargs...)
    par = recovkw(ParDetrendpol, kwargs).par
    Detrendpol(par)
end

""" 
    transf(object::Detrendpol, X)
    transf!(object::Detrendpol, X::Matrix{Q}) where {Q<:Float}
Compute the preprocessed data from a model.
* `object` : Model.
* `X` : X-data to transform.
""" 
function transf(object::Detrendpol, X)
    X = copy(ensure_mat(X))
    transf!(object, X)
    X
end

function transf!(object::Detrendpol, X::Matrix{Q}) where {Q<:Float}
    par = object.par
    p = nco(X)
    wls = Q.(collect(1:p))
    mu = meanv(wls)
    sigma = stdv(wls)
    @. wls = (wls - mu) / sigma
    P = similar(X, p, par.degree + 1)
    @inbounds for j = 0:par.degree
        P[:, j + 1] .= wls.^j
    end
    if par.degree >= 2
        P .= Matrix(qr(P).Q)
    end
    Pt = P'
    PtP = Pt * P
    A = inv(PtP) * Pt
    @inbounds for i in axes(X, 1)
    # Not faster: @Threads.threads
        y = vrow(X, i)
        X[i, :] .= y - P * A * y
    end
end

"""
    detrend_lo(; kwargs...)
    detrend_lo(X; kwargs...)
Baseline correction of each row of X-data by LOESS regression.
* `X` : X-data (n, p).
Keyword arguments:
* `span` : Window for neighborhood selection (level of smoothing) for the local fitting, typically proportion 
    within [0, 1].
* `degree` : Polynomial degree for the local fitting.

De-trend transformation: The function fits a baseline by LOESS regression (function `loessr`) for each 
observation and returns the residuals (= signals corrected from the baseline).

# Examples
```julia
using Jchemo, JchemoData, JLD2, CairoMakie
path_jdat = dirname(dirname(pathof(JchemoData)))
db = joinpath(path_jdat, "data/cassav.jld2") 
@load db dat
@names dat
X = dat.X
year = dat.Y.year
s = year .<= 2012
Xtrain = X[s, :]
Xtest = rmrow(X, s)
wlst = names(dat.X)
wl = parse.(Float64, wlst)
plotsp(X, wl; nsamp = 20).f

model = detrend_lo(span = .8)
fit!(model, Xtrain)
Xptrain = transf(model, Xtrain)
Xptest = transf(model, Xtest)
plotsp(Xptrain, wl).f
plotsp(Xptest, wl).f

# Example on 1 spectrum
i = 2
zX = Matrix(X)[i:i, :]
model = detrend_lo(span = .75)
fit!(model, zX)
zXc = transf(model, zX)   # = corrected spectrum 
B = zX - zXc              # = estimated baseline
f, ax = plotsp(zX, wl)
lines!(wl, vec(B); color = :blue)
lines!(wl, vec(zXc); color = :black)
f
```
""" 
detrend_lo(; kwargs...) = JchemoModel(detrend_lo, nothing, kwargs)

function detrend_lo(X; kwargs...)
    X = ensure_mat(X)
    par = recovkw(ParDetrendlo{eltype(X)}, kwargs).par
    Detrendlo(par)
end

""" 
    transf(object::Detrendlo, X)
    transf!(object::Detrendlo, X::Matrix{Q}) where {Q<:Float}
Compute the preprocessed data from a model.
* `object` : Model.
* `X` : X-data to transform.
""" 
function transf(object::Detrendlo, X)
    X = copy(ensure_mat(X))
    transf!(object, X)
    X
end

function transf!(object::Detrendlo, X::Matrix{Q}) where {Q<:Float}
    p = nco(X)
    x = Q.(collect(1:p))
    @inbounds for i in axes(X, 1)
    # Not faster: @Threads.threads
        y = vec(vrow(X, i))
        fitm = loessr(x, y; object.par.span, object.par.degree)
        X[i, :] .= y - vec(predict(fitm, x).pred)
    end
end

"""
    fdif(; kwargs...)
    fdif(X; kwargs...)
Finite differences (discrete derivates) for each row of X-data. 
* `X` : X-data (n, p).
Keyword arguments:
* `npoint` : Nb. points involved in the window for the finite differences. The range of the window (= nb. intervals 
of two successive colums) is npoint - 1.

The method reduces the column-dimension: 
* (n, p) --> (n, p - npoint + 1). 

# Examples
```julia
using Jchemo, JchemoData, JLD2, CairoMakie
path_jdat = dirname(dirname(pathof(JchemoData)))
db = joinpath(path_jdat, "data/cassav.jld2") 
@load db dat
@names dat
X = dat.X
year = dat.Y.year
s = year .<= 2012
Xtrain = X[s, :]
Xtest = rmrow(X, s)
wlst = names(dat.X)
wl = parse.(Float64, wlst)
plotsp(X, wl; nsamp = 20).f

model = fdif(npoint = 2) 
fit!(model, Xtrain)
Xptrain = transf(model, Xtrain)
Xptest = transf(model, Xtest)
plotsp(Xptrain).f
plotsp(Xptest).f
```
""" 
fdif(; kwargs...) = JchemoModel(fdif, nothing, kwargs)

function fdif(X; kwargs...)
    par = recovkw(ParFdif, kwargs).par
    Fdif(par)
end

""" 
    transf(object::Fdif, X)
    transf!(object::Fdif, X::Matrix{Q}, M::Matrix{Q}) where {Q<:Float}
Compute the preprocessed data from a model.
* `object` : Model.
* `X` : X-data to transform.
* `M` : Pre-allocated output matrix (n, p - npoint + 1).
The in-place function stores the output in `M`.
""" 
function transf(object::Fdif, X)
    X = ensure_mat(X)
    n, p = size(X)
    npoint = object.par.npoint
    M = similar(X, n, p - npoint + 1)
    transf!(object, X, M)
    M
end

function transf!(object::Fdif, X::Matrix{Q}, M::Matrix{Q}) where {Q<:Float}
    p = nco(X)
    npoint = object.par.npoint
    pc = p - npoint + 1
    @Threads.threads for j = 1:pc
        M[:, j] .= vcol(X, j + npoint - 1) .- vcol(X, j)
    end
end

"""
    mavg(; kwargs...)
    mavg(X; kwargs...)
Smoothing by moving averages of each row of X-data.
* `X` : X-data (n, p).
Keyword arguments:
* `npoint` : Nb. points involved in the window (length of the kernel).
 
The function returns a matrix (n, p).

The smoothing is computed by convolution with padding, using function `imfilter` of package ImageFiltering.jl. 
The centered kernel is `ones(npoint) / npoint`. Each returned point is located on the center of the kernel.
Assume a signal x of length p (row of `X`) correponding to a vector wl of p wavelengths (or other indexes). 

**For instance:**

If `npoint = 3`, the  kernel is kern = [.33, .33, .33], and: 
- The output value at index i = 1 is: dot(kern, [x[1], x[1], x[2]]) (padding). The corresponding wavelength 
    is: wl[1].
- The output value at index i = 4 is: dot(kern, [x[3], x[4], x[5]]). The corresponding wavelength is: wl[4]

If `npoint = 4`, the  kernel is kern = [.25, .25, .25, .25], and: 
- The output value at index i = 1 is: dot(kern, x[1], x[1], x[2], x[3]) (padding). The corresponding 
    wavelength is: (wl[1] + wl[2]) / 2.
- The output value at index i = 4 is: dot(kern, [x[3], x[4], x[5], x[6]]). The corresponding wavelength 
    is: (wl[4] + wl[5]) / 2.

# References
https://github.com/JuliaImages/ImageFiltering.jl

# Examples
```julia
using Jchemo, JchemoData, JLD2, CairoMakie
path_jdat = dirname(dirname(pathof(JchemoData)))
db = joinpath(path_jdat, "data/cassav.jld2") 
@load db dat
@names dat
X = dat.X
year = dat.Y.year
s = year .<= 2012
Xtrain = X[s, :]
Xtest = rmrow(X, s)
wlst = names(dat.X)
wl = parse.(Float64, wlst)
plotsp(X, wl; nsamp = 20).f

model = mavg(npoint = 10) 
fit!(model, Xtrain)
Xptrain = transf(model, Xtrain)
Xptest = transf(model, Xtest)
plotsp(Xptrain).f
plotsp(Xptest).f
```
""" 
mavg(; kwargs...) = JchemoModel(mavg, nothing, kwargs)

function mavg(X; kwargs...)
    par = recovkw(ParMavg, kwargs).par
    Mavg(par)
end

""" 
    transf(object::Mavg, X)
    transf!(object::Mavg, X::Matrix{Q}) where {Q<:Float}
Compute the preprocessed data from a model.
* `object` : Model.
* `X` : X-data to transform.
""" 
function transf(object::Mavg, X)
    X = copy(ensure_mat(X))
    transf!(object, X)
    X
end

function transf!(object::Mavg, X::Matrix{Q}) where {Q<:Float}
    p = nco(X)
    npoint = object.par.npoint
    kern = ImageFiltering.centered(ones(npoint) / npoint) 
    out = similar(X, p) 
    @inbounds for i in axes(X, 1)
        ImageFiltering.imfilter!(out, vrow(X, i), kern)
        X[i, :] .= out
    end
    # Not faster
    #@Threads.threads for i in axes(X, 1)
    #    X[i, :] .= imfilter(vrow(X, i), kern)
    #end
end

"""
    msc()
    msc(X)
    msc(X, xref)
Multiplicative scatter correction (MSC).
* `X` : X-data (n, p).
* `xref` : Eventual reference vector (p).

If `xref` is not given, the reference vector is computed as the column mean of `X`.
 
# References
Afseth, N.K., Kohler, A., 2012. Extended multiplicative signal correction in vibrational spectroscopy, a tutorial. 
Chemometrics and Intelligent Laboratory Systems, Special Issue Section: Selected Papers from the 1st African-European 
Conference on Chemometrics, Rabat, Morocco, September 2010 Special Issue Section: Preprocessing methods Special Issue 
Section: Spectroscopic imaging 117, 92–99. https://doi.org/10.1016/j.chemolab.2012.03.004

Martens, H., Næs, T. (1989) Multivariate calibration. Chichester: Wiley.

# Examples
```julia
using Jchemo, JchemoData, JLD2, CairoMakie
path_jdat = dirname(dirname(pathof(JchemoData)))
db = joinpath(path_jdat, "data/cassav.jld2") 
@load db dat
@names dat
X = dat.X
year = dat.Y.year
s = year .<= 2012
Xtrain = X[s, :]
Xtest = rmrow(X, s)
wlst = names(dat.X)
wl = parse.(Float64, wlst)
plotsp(Xtrain, wl).f
plotsp(Xtest, wl).f

model = msc() 
fit!(model, Xtrain)
fitm = model.fitm
@names fitm
@head Xptrain = transf(model, Xtrain)
@head Xptest = transf(model, Xtest)
plotsp(Xptrain, wl).f
plotsp(Xptest, wl).f

#### Direct

fitm = msc(Xtrain) 
#fitm = msc(Xtrain, colmean(Xtrain)) 
#fitm = msc(Xtrain, colmed(Xtrain)) 
@head transf(fitm, Xtrain)
```
""" 
msc(; kwargs...) = JchemoModel(msc, nothing, kwargs)

struct Msc
    xref::Vector
end

msc(X, xref) = Msc(vec(xref))

msc(X) = msc(X, colmean(X)) 

function transf(object::Msc, X)
    X = copy(ensure_mat(X))
    transf!(object, X)
    X
end

function transf!(object::Msc, X::Matrix{Q}) where {Q<:Float}
    Xt = X'
    fitm = mlr(object.xref, Xt)
    @. Xt = Xt - fitm.int
    fscale!(Xt, vec(fitm.B))
    X .= Xt'
end

"""
    emsc(; kwargs...)
    emsc(X; kwargs...)
    emsc(X, xref; kwargs...)
Extended multiplicative scatter correction (EMSC).
* `X` : X-data (n, p).
* `xref` : Eventual reference vector (p).
* `degree` : Degree of the polynom.

This function implements the polynomial version of EMSC. The case `degree = 0` corresponds to MSC (function `msc`). 

If `xref` is not given, the reference vector is computed as the column mean of `X`.
 
# References
Afseth, N.K., Kohler, A., 2012. Extended multiplicative signal correction in vibrational spectroscopy, a tutorial. 
Chemometrics and Intelligent Laboratory Systems, Special Issue Section: Selected Papers from the 1st African-European 
Conference on Chemometrics, Rabat, Morocco, September 2010 Special Issue Section: Preprocessing methods Special Issue 
Section: Spectroscopic imaging 117, 92–99. https://doi.org/10.1016/j.chemolab.2012.03.004

Martens, H., Stark, E., 1991. Extended multiplicative signal correction and spectral interference subtraction: 
New preprocessing methods for near infrared spectroscopy. Journal of Pharmaceutical and Biomedical Analysis, 
Invited Papers from the International Symposium organized by the Swedish Academy of Pharmaceutical Sciences 9, 625–635. 
https://doi.org/10.1016/0731-7085(91)80188-F

# Examples
```julia
using Jchemo, JchemoData, JLD2, CairoMakie
path_jdat = dirname(dirname(pathof(JchemoData)))
db = joinpath(path_jdat, "data/cassav.jld2") 
@load db dat
@names dat
X = dat.X
year = dat.Y.year
s = year .<= 2012
Xtrain = X[s, :]
Xtest = rmrow(X, s)
wlst = names(dat.X)
wl = parse.(Float64, wlst)
plotsp(Xtrain, wl).f
plotsp(Xtest, wl).f

degree = 2
model = emsc(; degree)
fit!(model, Xtrain)
@names model.fitm
@head Xptrain = transf(model, Xtrain)
@head Xptest = transf(model, Xtest)
plotsp(Xptrain, wl).f
plotsp(Xptest, wl).f

#### Direct

degree = 2
fitm = emsc(Xtrain; degree) 
#fitm = emsc(Xtrain, colmean(Xtrain); degree) 
#fitm = emsc(Xtrain, colmed(Xtrain); degree) 
@head transf(fitm, Xtrain)
```
""" 
emsc(; kwargs...) = JchemoModel(emsc, nothing, kwargs)

function emsc(X, xref; kwargs...)
    X = ensure_mat(X)
    Q = eltype(X)
    par = recovkw(ParEmsc, kwargs).par
    p = length(xref) 
    wls = Q.(collect(1:p))
    mu = meanv(wls)
    sigma = stdv(wls)
    @. wls = (wls - mu) / sigma
    P = similar(xref, p, par.degree + 1)
    @inbounds for j = 0:par.degree
        P[:, j + 1] .= wls.^j
    end
    if par.degree >= 2
        P .= Matrix(qr(P).Q)
    end
    Xr = hcat(xref, P)
    Emsc(xref, Xr, par)
end

emsc(X; kwargs...) = emsc(X, colmean(X); kwargs...)

function transf(object::Emsc, X)
    X = copy(ensure_mat(X))
    transf!(object, X)
    X
end

function transf!(object::Emsc, X::Matrix{Q}) where {Q<:Float}
    m, p = size(X)
    npar = nco(object.Xr)
    Xt = X'
    Xrt = object.Xr'
    XrtXr = Xrt * object.Xr
    B = inv(XrtXr) * Xrt * Xt 
    u = 2:npar
    @inbounds for i = 1:m
        @inbounds for j = 1:p
            X[i, j] = (X[i, j] - object.Xr[j, u]' * vrow(B[:, i], u)) / B[1, i]
        end
    end
end

""" 
    savgk(nhwindow::Int, degree::Int, deriv::Int)
Compute the kernel of the Savitzky-Golay filter.
* `nhwindow` : Nb. points (>= 1) of the half window.
* `degree` : Degree of the smoothing polynom, where 1 <= `degree` <= 2 * nhwindow.
* `deriv` : Derivation order, where 0 <= `deriv` <= degree.

The size of the kernel is odd (npoint = 2 * nhwindow + 1): 
* x[-nhwindow], x[-nhwindow+1], ..., x[0], ...., x[nhwindow-1], x[nhwindow].

If `deriv` = 0, there is no derivation (only polynomial smoothing).

The case `degree` = 0 (i.e. simple moving average) is not allowed by the funtion.

# References
Luo, J., Ying, K., Bai, J., 2005. Savitzky–Golay smoothing and differentiation filter for even number data. Signal 
Processing 85, 1429–1434. https://doi.org/10.1016/j.sigpro.2005.02.002

# Examples
```julia
using Jchemo
res = savgk(21, 3, 2)
@names res
res.S 
res.G 
res.kern
```
""" 
function savgk(nhwindow::Int, degree::Int, deriv::Int)
    @assert nhwindow >= 1 "Argument 'nhwindow' must be >= 1."
    @assert 1 <= degree <= 2 * nhwindow "Argument 'degree' must agree with: 1 <= 'degree' <= 2 * 'nhwindow'."
    @assert 0 <= deriv <= degree "Argument 'deriv' must agree with: 0 <= 'deriv' <= 'degree'."
    npoint = 2 * nhwindow + 1
    S = zeros(Int, npoint, degree + 1) ;
    u = collect(-nhwindow:nhwindow)
    @inbounds for j in 0:degree
        S[:, j + 1] .= u.^j
    end
    G = S * inv(S' * S)
    kern = (-1)^deriv * factorial(deriv) * vcol(G, deriv + 1) # = h_d in Luo et al. 2005 Eq.5
    (S = S, G, kern)
end

"""
    savgol(; kwargs...)
    savgol(X; kwargs...)
Savitzky-Golay derivation and smoothing of each row of X-data.
* `X` : X-data (n, p).
Keyword arguments:
* `npoint` : Size of the filter (nb. points involved in the kernel). Must be odd and >= 3. 
    The half-window size is nhwindow = (`npoint` - 1) / 2.
* `deriv` : Derivation order. Must be: 0 <= `deriv` <= `degree`.
* `degree` : Degree of the smoothing polynom. Must be: 1 <= `degree` <= `npoint` - 1.

The smoothing is computed by convolution (**with padding**), using function imfilter of package ImageFiltering.jl. 
Each returned point is located on the center of the kernel. The kernel is computed with function `savgk`.

The function returns a matrix (n, p).

# References 
Luo, J., Ying, K., Bai, J., 2005. Savitzky–Golay smoothing and differentiation filter for 
even number data. Signal Processing 85, 1429–1434. https://doi.org/10.1016/j.sigpro.2005.02.002

Savitzky, A., Golay, M.J.E., 2002. Smoothing and Differentiation of Data by Simplified Least Squares Procedures. 
[WWW Document]. https://doi.org/10.1021/ac60214a047

Schafer, R.W., 2011. What Is a Savitzky-Golay Filter? [Lecture Notes]. IEEE Signal Processing Magazine 28, 111–117.
https://doi.org/10.1109/MSP.2011.941097

# Examples
```julia
using Jchemo, JchemoData, JLD2, CairoMakie
path_jdat = dirname(dirname(pathof(JchemoData)))
db = joinpath(path_jdat, "data/cassav.jld2") 
@load db dat
@names dat
X = dat.X
year = dat.Y.year
s = year .<= 2012
Xtrain = X[s, :]
Xtest = rmrow(X, s)
wlst = names(dat.X)
wl = parse.(Float64, wlst)
plotsp(X, wl; nsamp = 20).f

npoint = 11 ; deriv = 2 ; degree = 2
model = savgol(; npoint, deriv, degree) 
fit!(model, Xtrain)
Xptrain = transf(model, Xtrain)
Xptest = transf(model, Xtest)
plotsp(Xptrain).f
plotsp(Xptest).f

####### Gaussian signal 

u = -15:.1:15
n = length(u)
x = exp.(-.5 * u.^2) / sqrt(2 * pi) + .03 * randn(n)
M = 10  # half window
N = 3   # degree
deriv = 0
#deriv = 1
model = savgol(; npoint = 2M + 1, degree = N, deriv)
fit!(model, x')
xp = transf(model, x')
f, ax = plotsp(x', u; color = :blue)
lines!(ax, u, vec(xp); color = :red)
f
```
""" 
savgol(; kwargs...) = JchemoModel(savgol, nothing, kwargs)

function savgol(X; kwargs...)
    par = recovkw(ParSavgol, kwargs).par
    Savgol(par)
end

""" 
    transf(object::Savgol, X)
    transf!(object::Savgol, X::Matrix{Q}) where {Q<:Float}
Compute the preprocessed data from a model.
* `object` : Model.
* `X` : X-data to transform.
""" 
function transf(object::Savgol, X)
    X = copy(ensure_mat(X))
    transf!(object, X)
    X
end

function transf!(object::Savgol, X::Matrix{Q}) where {Q<:Float}
    npoint = object.par.npoint 
    @assert isodd(npoint) && npoint >= 3 "Argument 'npoint' must be an odd integer >= 3."
    p = nco(X)
    degree = object.par.degree
    nhwindow = Int((npoint - 1) / 2)
    deriv = object.par.deriv
    kern = savgk(nhwindow, degree, deriv).kern
    kernc = ImageFiltering.centered(kern)
    x = similar(X, p)
    @inbounds for i in axes(X, 1)
        # Convolution with "replicate" padding
        ImageFiltering.imfilter!(x, vrow(X, i), reflect(kernc))
        X[i, :] .= x
        # Alternatves not fasters (~ same)
        #ImageFiltering.imfilter!(X[i, :], vrow(X, i), reflect(kernc))
        #ImageFiltering.imfilter!(vrow(X, i), vrow(X, i), reflect(kernc))
    end
    # Not faster
    #@Threads.threads for i in axes(X, 1)
    #    X[i, :] .= imfilter(vrow(X, i), reflect(kernc))
    #end
end

"""
    snv(; kwargs...)
    snv(X; kwargs...)
Standard-normal-variate (SNV) transformation of each row of X-data.
* `X` : X-data (n, p).
Keyword arguments:
* `centrx` : Symbol defining the row centering. Possible values are: `:none` (no centering), 
    `:mean` (default), and `:med` (median). 
* `scalx` : Symbol defining the row scaling. Possible values are: `:none` (no scaling), 
    `:std` (uncorrected STD) (default), `:prt` (Pareto), and `:mad` (MAD).

# Examples
```julia
using Jchemo, JchemoData, JLD2, CairoMakie
path_jdat = dirname(dirname(pathof(JchemoData)))
db = joinpath(path_jdat, "data/cassav.jld2") 
@load db dat
@names dat
X = dat.X
year = dat.Y.year
s = year .<= 2012
Xtrain = X[s, :]
Xtest = rmrow(X, s)
wlst = names(dat.X)
wl = parse.(Float64, wlst)
plotsp(X, wl; nsamp = 20).f

model = snv() 
#model = snv(; scalx = :none) 
fit!(model, Xtrain)
Xptrain = transf(model, Xtrain)
Xptest = transf(model, Xtest)
plotsp(Xptrain).f
plotsp(Xptest).f
@head rowmean(Xptrain)
@head rowstd(Xptrain)
@head rowmean(Xptest)
@head rowstd(Xptest)
```
""" 
snv(; kwargs...) = JchemoModel(snv, nothing, kwargs)

function snv(X; kwargs...)
    par = recovkw(ParSnv, kwargs).par
    @assert @in(par.centrx, [:none, :mean, :med]) "Wrong value for argument 'centrx'."
    @assert @in(par.scalx, [:none, :std, :prt, :mad]) "Wrong value for argument 'scalx'."
    Snv(par)
end

""" 
    transf(object::Snv, X)
    transf!(object::Snv, X::Matrix{Q}) where {Q<:Float}
Compute the preprocessed data from a model.
* `object` : Model.
* `X` : X-data to transform.
""" 
function transf(object::Snv, X)
    X = copy(ensure_mat(X))
    transf!(object, X)
    X
end

function transf!(object::Snv, X::Matrix{Q}) where {Q<:Float}
    n = nro(X)
    centrx = object.par.centrx
    scalx = object.par.scalx
    if centrx === :none
        mu = zeros(Q, n)
    elseif centrx === :mean 
        mu = rowmean(X)
    elseif centrx === :med 
        mu = colmed(X')
    end
    if scalx === :none
        sigma = ones(Q, n)
    elseif scalx === :std
        sigma = rowstd(X)
    elseif scalx === :prt
        sigma = colprt(X')
    elseif scalx === :mad
        sigma = colmad(X')
    end
    # Not faster: @Threads.threads
    @inbounds for j in axes(X, 2)
        X[:, j] .= (vcol(X, j) .- mu) ./ sigma
    end
end

"""
    snorm()
    snorm(X)
Row-wise norming of X-data.
* `X` : X-data (n, p).

Each row of `X` is divide by its norm.

# Examples
```julia
using Jchemo, JchemoData, JLD2, CairoMakie
path_jdat = dirname(dirname(pathof(JchemoData)))
db = joinpath(path_jdat, "data/cassav.jld2") 
@load db dat
@names dat
X = dat.X
year = dat.Y.year
s = year .<= 2012
Xtrain = X[s, :]
Xtest = rmrow(X, s)
wlst = names(dat.X)
wl = parse.(Float64, wlst)
plotsp(X, wl; nsamp = 20).f

model = snorm()
fit!(model, Xtrain)
Xptrain = transf(model, Xtrain)
Xptest = transf(model, Xtest)
plotsp(Xptrain).f
plotsp(Xptest).f
@head rownorm(Xptrain)
@head rownorm(Xptest)
```
""" 
snorm(; kwargs...) = JchemoModel(snorm, nothing, kwargs)

function snorm(X)
    Snorm()
end

""" 
    transf(object::Snorm, X)
    transf!(object::Snorm, X::Matrix{Q}) where {Q<:Float}
Compute the preprocessed data from a model.
* `object` : Model.
* `X` : X-data to transform.
""" 
function transf(object::Snorm, X)
    X = copy(ensure_mat(X))
    transf!(object, X)
    X
end

function transf!(object::Snorm, X::Matrix{Q}) where {Q<:Float}
    X ./= rownorm(X)
end

""" 
    interpl(; kwargs...)
    interpl(X; kwargs...)
Sampling spectra by interpolation.
* `X` : Matrix (n, p) of spectra (rows).
Keyword arguments:
* `wl` : Values representing the column "names" of `X`. Must be a numeric vector of length p, or an AbstractRange, 
    with increasing values.
* `wlfin` : Final values (within the range of `wl`) where to interpolate each spectrum. Must be a numeric vector, 
    or an AbstractRange, with increasing values.

The function implements a cubic spline interpolation using package DataInterpolations.jl.

# References
http://github.com/SciML/DataInterpolations.jl

Bhagavan et al. 2024, https://doi.org/10.21105/joss.06917

# Examples
```julia
using Jchemo, JchemoData, JLD2, CairoMakie
path_jdat = dirname(dirname(pathof(JchemoData)))
db = joinpath(path_jdat, "data/cassav.jld2") 
@load db dat
@names dat
X = dat.X
year = dat.Y.year
s = year .<= 2012
Xtrain = X[s, :]
Xtest = rmrow(X, s)
wlst = names(dat.X)
wl = parse.(Float64, wlst)
plotsp(X, wl; nsamp = 20).f

wlfin = range(500, 2400, length = 10)
#wlfin = collect(range(500, 2400, length = 10))
model = interpl(; wl, wlfin)
fit!(model, Xtrain)
Xptrain = transf(model, Xtrain)
Xptest = transf(model, Xtest)
plotsp(Xptrain).f
plotsp(Xptest).f
```
"""
interpl(; kwargs...) = JchemoModel(interpl, nothing, kwargs)

function interpl(X; kwargs...)
    X = ensure_mat(X)
    par = recovkw(ParInterpl{eltype(X)}, kwargs).par
    Interpl(par)
end

""" 
    transf(object::Interpl, X)
    transf!(object::Interpl, X::Matrix{Q}, M::Matrix{Q}) where {Q<:Float}
Compute the preprocessed data from a model.
* `object` : Model.
* `X` : X-data to transform.
* `M` : Pre-allocated output matrix (n, p).
The in-place function stores the output in `M`.
""" 
function transf(object::Interpl, X)
    X = ensure_mat(X)
    n = nro(X)
    p = length(object.par.wlfin)
    M = similar(X, n, p)
    transf!(object, X, M)
    M
end

function transf!(object::Interpl, X::Matrix{Q}, M::Matrix{Q}) where {Q<:Float}
    algo = DataInterpolations.CubicSpline
    #algo = DataInterpolations.LinearInterpolation
    # Not faster: @Threads.threads
    @inbounds for i in axes(X, 1)
        # argument 'extrapolate' has been removed for CubicSpline
        # ==> removed from 'interpl' since Jchemo_0.8.4
        itp = algo(vrow(X, i), object.par.wl)
        M[i, :] .= itp.(object.par.wlfin)
    end
end
#cubic_spline(y, x) = DataInterpolations.CubicSpline(y, x)
#linear_int(y, x) = DataInterpolations.LinearInterpolation(y, x)
#quadratic_int(y, x) = DataInterpolations.QuadraticInterpolation(y, x)
#quadratic_spline(y, x) = DataInterpolations.QuadraticSpline(y, x)


