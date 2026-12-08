"""
    plotxy(x, y; 
        size::Tuple{Int, Int} = (500, 300), color = nothing, ellipse::Bool = false, 
        prob = .95, circle::Bool = false, bisect::Bool = false, zeros::Bool = false,
        xticks::Union{Nothing, AbstMatVec{Q}} = nothing, yticks::Union{Nothing, AbstMatVec{Q}} = nothing, 
        xlabel = "", ylabel = "", title = "", kwargs...) where Q<:Real
    plotxy(x, y, group::Union{Vector{<: Real}, Vector{String}, Vector{Symbol}}; 
        size::Tuple{Int, Int} = (600, 350), color = nothing, ellipse::Bool = false, 
        prob = .95, circle::Bool = false, bisect::Bool = false, zeros::Bool = false,
        xticks::Union{Nothing, AbstMatVec{Q}} = nothing, yticks::Union{Nothing, AbstMatVec{Q}} = nothing, 
        xlabel = "", ylabel = "", title = "",  # allow LaTexStrings
        leg::Bool = true, leg_title = "Group", kwargs...) where Q<:Real
2-D scatter plot of x-y data
* `x` : A x-vector (n).
* `y` : A y-vector (n). 
* `group` : Categorical variable defining groups (n). 
Keyword arguments:
* `size` : Size (horizontal, vertical) of the figure.
* `color` : Set color(s). If `group` if used, `color` must be a vector of same length as the number of levels in `group`.
* `ellipse` : Boolean. Draw an ellipse of confidence, assuming a Ch-square distribution with df = 2. If `group` 
    is used, one ellipse is drawn per group.
* `prob` : Probability for the ellipse of confidence.
*  `bisect` : Boolean. Draw a bisector.
*  `zeros` : Boolean. Draw horizontal and vertical axes passing 
    through origin (0, 0).
*  `xlabel` : Label for the x-axis.
*  `ylabel` : Label for the y-axis.
*  `title` : Title of the graphic.
* `leg` : Boolean. If `group` is used, display a legend or not.
* `leg_title` : Title of the legend.
* `kwargs` : Optional arguments to pass in function `scatter` of Makie.

To use the function, a backend (e.g., CairoMakie) has to be specified.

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
lev = mlev(string.(year))
nlev = length(lev)

model = pcasvd(nlv = 5)  
fit!(model, X) 
@head T = model.fitm.T

plotxy(T[:, 1], T[:, 2]; color = (:red, .5)).f

plotxy(T[:, 1], T[:, 2], year; ellipse = true, xlabel = "PC1", ylabel = "PC2").f

i = 2
colm = cgrad(:Dark2_5, nlev; categorical = true)
plotxy(T[:, i], T[:, i + 1], year; color = colm, xlabel = string("PC", i), ylabel = string("PC", i + 1), zeros = true, 
    ellipse = true).f

plotxy(T[:, 1], T[:, 2], year).lev

plotxy(collect(1:5), collect(1:5)).f

y = reshape(rand(5), 5, 1)
plotxy(collect(1:5), y).f

# Several layers can be added
# (same syntax as in Makie)
A = rand(50, 2)
f, ax = plotxy(A[:, 1], A[:, 2]; xlabel = "x1", ylabel = "x2")
ylims!(ax, -1, 2)
hlines!(ax, 0.5; color = :red, linestyle = :dot)
f
```
""" 
function plotxy(x, y; 
        size::Tuple{Int, Int} = (500, 300), color = nothing, ellipse::Bool = false, 
        prob = .95, circle::Bool = false, bisect::Bool = false, zeros::Bool = false,
        xticks::Union{Nothing, AbstMatVec{Q}} = nothing, yticks::Union{Nothing, AbstMatVec{Q}} = nothing, 
        xlabel = "", ylabel = "", title = "", kwargs...) where Q<:Real
    x = vec(x)
    y = ensure_vec(y)
    f = Figure(; size)
    # Ticks (to improve)
    if isnothing(xticks) && isnothing(yticks)
        ax = Axis(f; xlabel, ylabel, title)
    elseif !isnothing(xticks) && isnothing(yticks)
        ax = Axis(f; xticks, xlabel, ylabel, title)
    elseif isnothing(xticks) && !isnothing(yticks)
        ax = Axis(f; yticks, xlabel, ylabel, title)        
    else 
        ax = Axis(f; xticks, yticks, xlabel, ylabel, title)
    end
    # End
    if isnothing(color)
        scatter!(ax, x, y; kwargs...)
    else
        scatter!(ax, x, y; color, kwargs...)
    end
    lw = .8
    if ellipse
        X = hcat(x, y)
        xcenters = colmean(X)
        radius = sqrt(quantile(Distributions.Chi(2), prob))
        res = Jchemo.ellipse(cov(X); mu = xcenters, radius)
        if isnothing(color)
            lines!(ax, res.X; color = :grey40, linewidth = lw)
        else
            lines!(ax, res.X; color, linewidth = lw)
        end 
    end
    if circle
        z = Jchemo.ellipse(diagm(ones(2))).X
        lines!(ax, z; color = :grey60, linewidth = lw)
    end
    if bisect
        ablines!(ax, 0, 1; color = :grey, linewidth = lw)
    end
    if zeros
        hlines!(0; color = :grey60, linewidth = lw)
        vlines!(0; color = :grey60, linewidth = lw)
    end
    f[1, 1] = ax
    (f = f, ax)
end

function plotxy(x, y, group::Union{Vector{<: Real}, Vector{String}, Vector{Symbol}}; 
        size::Tuple{Int, Int} = (600, 350), color = nothing, ellipse::Bool = false, 
        prob = .95, circle::Bool = false, bisect::Bool = false, zeros::Bool = false,
        xticks::Union{Nothing, AbstMatVec{Q}} = nothing, yticks::Union{Nothing, AbstMatVec{Q}} = nothing, 
        xlabel = "", ylabel = "", title = "", leg::Bool = true, leg_title = "Group", kwargs...) where Q<:Real
    x = vec(x)
    y = ensure_vec(y)
    lev = sort(unique(group))
    @assert isnothing(color) || (length(color) == length(lev)) "Argument 'color' must be 'nothing' or a vector of length equal to the nb. of group levels."
    lab = string.(lev)
    f = Figure(; size)
    # Ticks (to improve)
    if isnothing(xticks) && isnothing(yticks)
        ax = Axis(f; xlabel, ylabel, title)
    elseif !isnothing(xticks) && isnothing(yticks)
        ax = Axis(f; xticks, xlabel, ylabel, title)
    elseif isnothing(xticks) && !isnothing(yticks)
        ax = Axis(f; yticks, xlabel, ylabel, title)        
    else 
        ax = Axis(f; xticks, yticks, xlabel, ylabel, title)
    end
    # End
    lw = .8
    @inbounds for i in eachindex(lev)
        s = group .== lev[i]
        zx = x[s]
        zy = y[s]
        if isnothing(color)
            scatter!(ax, zx, zy; label = lab[i], kwargs...)
        else
            scatter!(ax, zx, zy; label = lab[i], color = color[i], kwargs...)
        end
        if ellipse
            X = hcat(zx, zy)
            xcenters = colmean(X)
            radius = sqrt(quantile(Chi(2), prob))
            res = Jchemo.ellipse(cov(X); mu = xcenters, radius)
            if isnothing(color)
                lines!(ax, res.X; color = :grey40, linewidth = lw)
            else
                lines!(ax, res.X; color = color[i], linewidth = lw)
            end 
        end
    end
    if circle
        res = Jchemo.ellipse(diagm(ones(2))).X
        lines!(ax, res; color = :grey60, linewidth = lw)
    end
    if bisect
        ablines!(ax, 0, 1; linewidth = lw)
    end
    if zeros
        hlines!(0; color = :grey60, linewidth = lw)
        vlines!(0; color = :grey60, linewidth = lw)
    end
    f[1, 1] = ax
    if leg
        f[1, 2] = Legend(f, ax, leg_title; framevisible = false)
    end
    (f = f, ax = ax, lev = lev)
end

