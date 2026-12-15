"""
    mblock(X, listbl)
Make blocks from a matrix.
* `X` : X-data (n, p).
* `listbl` : A vector whose each component defines the colum numbers defining a block in `X`.
    The length of `listbl` is the number of blocks.

The function returns a list (vector) of blocks.

# Examples
```julia
using Jchemo
n = 5 ; p = 10 
X = rand(n, p) 
listbl = [3:4, 1, [6; 8:10]]

Xbl = mblock(X, listbl)
Xbl[1]
Xbl[2]
Xbl[3]
```
"""
function mblock(X, listbl) 
    Q = eltype(X[1, 1])
    nbl = length(listbl)
    Xbl = list(Matrix{Q}, nbl)
    @inbounds for k in eachindex(Xbl)
        Xbl[k] = ensure_mat(vcol(X, listbl[k]))  # initial selection can be a vector
    end
    Xbl
end 

"""
    blockscal(; kwargs...)
    blockscal(Xbl; kwargs...)
    blockscal(Xbl::Vector{Matrix{Q}}, weights::ProbabilityWeights{Q}; kwargs...) where {Q<:Float} 
Scale multiblock X-data.
* `Xbl` : List of blocks (vector of matrices) of X-data. For instance, output of function `mblock` from data (n, p).  
* `weights` : Weights (n) of the observations (rows of the blocks). Must be of type `ProbabilityWeights` 
    (see e.g., function `pweight`).
Keyword arguments:
* `centrx` : Symbol, or a vector of symbols (of length equal to the number of blocks), defining
    the column centering in each block (before the block scaling). Possible values are: `:none` (default), 
    `:mean`, and `:med` (median). If not a vector, the same value
    is applied to each block.
* `scalx` : Symbol, or a vector of symbols (of length equal to the number of blocks), defining
    the column scaling in each block (before the block scaling). Possible values are: `:none` (default), 
    `:std` (uncorrected STD), `:prt` (Pareto), and `:mad` (MAD). If not a vector, the same value
    is applied to each block.
* `bscal` : Type of block scaling. Possible values are: `:none` (default), `:frob`, `:mfa`, `:ncol`, `:std`. 
    See thereafter.

If implemented, the successive operations are:
1) column centering, 
2) column scaling 
3) and finally block scaling. 

Types of block scaling:
* `:none` : No block scaling. 
* `:frob` : Let D be the diagonal matrix of vector `weights.values`. Each block X is divided
    by its Frobenius norm  = sqrt(tr(X' * D * X)). After this scaling, tr(X' * D * X) = 1.
* `:mfa` : Each block X is divided by sv, where sv is the dominant singular value of X 
    (this is the "MFA" approach; "AFM "in French).
* `:ncol` : Each block X is divided by the nb. of columns of the block.
* `:std` : Each block X is divided by sqrt(sum(weighted variances of the block-columns)). 
    After this scaling, sum(weighted variances of the block-columns) = 1.

# Examples
```julia
using Jchemo

n = 5 ; m = 3 ; p = 10 
X = rand(n, p) 
Xnew = rand(m, p)
listbl = [3:4, 1, [6; 8:10]]
Xbl = mblock(X, listbl) 
Xblnew = mblock(Xnew, listbl) 
@head Xbl[3]

centrx = :mean ; scalx = :std ; bscal = :frob
#centrx = [:none, :mean, :mean] ; scalx = [:none, :none, :std] ; bscal = :none 
model = blockscal(; centrx, scalx, bscal)
fit!(model, Xbl)
@names fitm = model.fitm
length(fitm.csx)
k = 1
@show fitm.csx[k].centers
@show fitm.csx[k].scales
@show fitm.bscales
# Data transformation
vXbl = transf(model, Xbl) ; 
@head vXbl[k]

zXblnew = transf(model, Xblnew) ; 
zXblnew[k]
```
"""
blockscal(; kwargs...) = JchemoModel(blockscal, nothing, kwargs)

function blockscal(Xbl; kwargs...)
    Xbl = ensure_mat.(Xbl)
    n = nro(Xbl[1])
    blockscal(Xbl, pweight(ones(eltype(Xbl[1]), n)); kwargs...)
end

function blockscal(Xbl::Vector{Matrix{Q}}, weights::ProbabilityWeights{Q}; kwargs...) where {Q<:Float}
    par = recovkw(ParBlock, kwargs).par
    @assert @in(par.bscal, [:none, :frob, :mfa, :ncol, :std]) "Wrong value for argument 'bscal'."
    nbl = length(Xbl)
    if isa(par.centrx, Symbol)
        par.centrx = [par.centrx for k in eachindex(Xbl)]
    end
    if isa(par.scalx, Symbol)
        par.scalx = [par.scalx for k in eachindex(Xbl)]
    end
    # Compute centers, scales and bscale for each block
    csx = list(Cscale{Q}, nbl) 
    bscales = ones(Q, nbl)
    for k in eachindex(Xbl)
        zX = copy(Xbl[k])
        # Block centers and scales 
        csx[k] = cscale(zX, weights; centrx = par.centrx[k], scalx = par.scalx[k])
        transf!(csx[k], zX)  # only required to compute bscal 
        # Block scales
        if par.bscal === :frob
            bscales[k] = frob(zX, weights)
        elseif par.bscal === :mfa
            fweightr!(zX, sqrt.(weights.values))
            bscales[k] = nipals(zX).sv
        elseif par.bscal === :ncol
            bscales[k] = nco(zX)
        elseif par.bscal === :std
            bscales[k] = sqrt(sum(colvar(zX, weights)))
        end        
    end
    Blockscal(csx, bscales, par)
end

""" 
    transf(object::Blockscal, Xbl)
    transf!(object::Blockscal, Xbl::Vector{Matrix{Q}}) where {Q<:Float}
Compute the preprocessed data from a model.
* `object` : The fitted model.
* `Xbl` : A list of blocks (vector of matrices) of X-data for which LVs are computed.
""" 
function transf(object::Blockscal, Xbl)
    Xbl = ensure_mat.(Xbl)
    vXbl = [copy(Xbl[k]) for k in eachindex(Xbl)]
    transf!(object, vXbl)
    vXbl
end

function transf!(object::Blockscal, Xbl::Vector{Matrix{Q}}) where {Q<:Float} 
    @inbounds for k in eachindex(Xbl)
        fcscale!(Xbl[k], object.csx[k].centers, object.csx[k].scales)
        Xbl[k] ./= object.bscales[k]
    end
end

"""
    fblockscal(Xbl, bscales)
    fblockscal!(Xbl::Vector{Matrix{Q}}, bscales::AbstractVector{Q}) where {Q<:Float}
Scale multiblock X-data.
* `Xbl` : List of blocks (vector of matrices) of X-data. For instance, output of function `mblock` from data (n, p).  
* `bscales` : A vector (of length equal to the nb. of blocks) of the scalars diving the blocks.

This function is not commonly used. See function `blockscal` instead.

# Examples
```julia
using Jchemo
n = 5 ; m = 3 ; p = 10 
X = rand(n, p) 
listbl = [3:4, 1, [6; 8:10]]
Xbl = mblock(X, listbl) 

bscales = 10 * ones(3)
vXbl = fblockscal(Xbl, bscales) ;
@head vXbl[3]
@head Xbl[3]

fblockscal!(Xbl, bscales) ;
@head Xbl[3]
```
"""
function fblockscal(Xbl, bscales)
    Xbl = ensure_mat.(Xbl)
    nbl = length(Xbl)  
    vXbl = list(Matrix{eltype(Xbl[1])}, nbl)
    @inbounds for k in eachindex(Xbl)
        vXbl[k] = copy(Xbl[k])
    end
    fblockscal!(vXbl, bscales)
end

function fblockscal!(Xbl::Vector{Matrix{Q}}, bscales::AbstractVector{Q}) where {Q<:Float}
    #Threads not faster
    @inbounds for k in eachindex(Xbl)
        Xbl[k] ./= bscales[k]
    end
    Xbl
end 

"""
    mbconcat()
    mbconcat(Xbl)
Concatenate horizontaly multiblock X-data.
* `Xbl` : List of blocks (vector of matrices) of X-data. For instance, output of function `mblock` from data (n, p).  

# Examples
```julia
using Jchemo
n = 5 ; m = 3 ; p = 9 
X = rand(n, p) 
Xnew = rand(m, p)
listbl = [3:4, 1, [6; 8:9]]
Xbl = mblock(X, listbl) 
Xblnew = mblock(Xnew, listbl) 
@head Xbl[3]

model = mbconcat() 
fit!(model, Xbl)
transf(model, Xbl)
transf(model, Xblnew)
```
"""
mbconcat(; kwargs...) = JchemoModel(mbconcat, nothing, kwargs)

function mbconcat(Xbl)
    Mbconcat(nothing)
end

""" 
    transf(object::Mbconcat, Xbl)
Compute the preprocessed data from a model.
* `object` : The fitted model.
* `Xbl` : A list of blocks (vector of matrices) of X-data for which LVs are computed.
""" 
transf(object::Mbconcat, Xbl) = fconcat(Xbl)

"""
    fconcat()
Concatenate horizontaly multiblock X-data.
* `Xbl` : List of blocks (vector of matrices) of X-data. For instance, output of function `mblock` from data (n, p).  

# Examples
```julia
using Jchemo
n = 5 ; m = 3 ; p = 9 
X = rand(n, p) 
Xnew = rand(m, p)
listbl = [3:4, 1, [6; 8:9]]
Xbl = mblock(X, listbl) 
Xblnew = mblock(Xnew, listbl) 
@head Xbl[3]

fconcat(Xbl)
```
"""
fconcat(Xbl) = reduce(hcat, ensure_mat.(Xbl))

