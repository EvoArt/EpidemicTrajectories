# What the functions of a model compute, for drawing it: their source, found from where they
# were defined, less what is there for the compiler. `model.β` reads `β`, `data.age[i, t]`
# reads `age[i, t]`, switches (constant `Bool`s) are resolved, and `-expm1(-x)` is
# `1 - exp(-x)`. Functions that are passed the parameters are followed.

struct _Def
    f::Any
    args::Vector{Symbol}
    body::Any
    defaults::Dict{Symbol,Any}      # of positional and keyword arguments
end
_Def(f, args, body) = _Def(f, args, body, Dict{Symbol,Any}())

_macro_symbol(x) = x isa Symbol ? x : x isa GlobalRef ? x.name :
    x isa Expr && x.head == :. && x.args[2] isa QuoteNode ? x.args[2].value : Symbol("")
_inner(x) = x isa Expr && x.head == :macrocall ? _inner(x.args[end]) : x
_arg_name(x) = x isa Symbol ? x : x isa Expr && x.head in (:(::), :kw, :(=), :...) && length(x.args) > 1 ?
    _arg_name(x.args[1]) : Symbol("")

# (name, args, body) of a function definition, or nothing.
function _as_def(x)
    x = _inner(x)
    x isa Expr && x.head in (:function, :(=)) && length(x.args) == 2 || return nothing
    call = x.args[1]
    while call isa Expr && call.head in (:where, :(::))
        call = call.args[1]
    end
    call isa Expr && call.head == :call || return nothing
    args = [_arg_name(a) for a in call.args[2:end] if !(a isa Expr && a.head == :parameters)]
    defaults = Dict{Symbol,Any}()
    for a in call.args[2:end], b in (a isa Expr && a.head == :parameters ? a.args : (a,))
        b isa Expr && b.head == :kw && (defaults[_arg_name(b.args[1])] = b.args[2])
    end
    (_macro_symbol(call.args[1]), args, x.args[2], defaults)
end

# The anonymous function `s` starts with, whatever comes after it: up to a comma, a closing
# bracket or a line end that completes it.
function _parse_lambda(s)
    depth = 0
    for (i, ch) in pairs(s)
        if depth <= 0 && ch in (',', ')', ']', '\n', ';')
            x = Meta.parse(SubString(s, 1, prevind(s, i)); raise=false)
            x isa Expr && x.head == :-> && return x
            depth < 0 && return nothing
        end
        depth += ch in ('(', '[', '{') ? 1 : ch in (')', ']', '}') ? -1 : 0
    end
    x = Meta.parse(s; raise=false)
    x isa Expr && x.head == :-> ? x : nothing
end

# The definition of `f`, or nothing when its source cannot be found (typed at the REPL, or
# the file has moved).
function _definition(f, nargs=nothing)
    f isa Function || return nothing
    ms = [m for m in methods(f) if nargs === nothing || m.nargs == nargs + 1]
    isempty(ms) && return nothing
    m = first(ms)
    file = String(m.file)
    isfile(file) || return nothing
    try
        text = read(file, String)
        starts = [1; [nextind(text, i) for i in findall(==('\n'), text)]]
        for l in m.line:-1:max(1, m.line - 3)
            l <= length(starts) && starts[l] <= ncodeunits(text) || continue
            def = _as_def(first(Meta.parse(text, starts[l]; raise=false)))
            def !== nothing && def[1] === nameof(f) && return _Def(f, def[2:4]...)
        end
        startswith(String(nameof(f)), "#") || return nothing
        # an anonymous function: the one on that line with as many arguments
        line = split(text, '\n')[m.line]
        found = Any[]
        for r in findall(r"\([^()]*\)\s*->", line)
            x = _parse_lambda(SubString(text, starts[m.line] + first(r) - 1))
            x isa Expr && x.head == :-> || continue
            args = x.args[1] isa Expr && x.args[1].head == :tuple ? map(_arg_name, x.args[1].args) : [_arg_name(x.args[1])]
            length(args) == m.nargs - 1 && push!(found, _Def(f, args, x.args[2]))
        end
        length(found) == 1 && return found[1]
    catch err
        err isa InterruptException && rethrow()
    end
    nothing
end

# What `name` means inside `f`: a captured variable or a global. Not for functions of Base or
# of this package.
function _lookup(f, name::Symbol)
    v = if hasfield(typeof(f), name)
        x = getfield(f, name)
        x isa Core.Box ? (isdefined(x, :contents) ? x.contents : nothing) : x
    else
        mod = parentmodule(f)
        isdefined(mod, name) ? getfield(mod, name) : nothing
    end
    v isa Function && parentmodule(v) in (Base, Core, Base.Math, EpidemicTrajectories) ? nothing : v
end

mutable struct _Tidy
    f::Any
    strip::Set{Symbol}         # `x.name` reads `name` for these x
    fields::Set{Symbol}        # and for any x when the name is one of these
    model::Set{Symbol}         # what the parameters are called here
    drop::Set{Symbol}          # not worth naming as the argument of another function
    types::Set{Symbol}
    calls::Vector{Any}         # functions passed the parameters: (name, function, arguments)
end
_Tidy(f, strip, model; fields=Set{Symbol}(), drop=strip) =
    _Tidy(f, Set{Symbol}(strip), fields, Set{Symbol}(model), Set{Symbol}(drop), Set{Symbol}(), Any[])

_is_type(x) = false
_is_type(x::Symbol) = x in (:Float64, :Int)
_is_type(x::Expr) = x.head == :call ? x.args[1] in (:promote_type, :typeof) || endswith(string(x.args[1]), "eltype") :
    x.head in (:if, :elseif) && length(x.args) == 3 && _is_type(x.args[2]) && _is_type(x.args[3])

_tidy(x, c::_Tidy) = x
_tidy(::LineNumberNode, c::_Tidy) = nothing
function _tidy(x::Symbol, c::_Tidy)
    x in (:true, :false) && return x === :true
    hasfield(typeof(c.f), x) && return x
    mod = parentmodule(c.f)
    isdefined(mod, x) && isconst(mod, x) && getfield(mod, x) isa Bool ? getfield(mod, x) : x
end
function _tidy(x::Expr, c::_Tidy)
    h = x.head
    if h == :block
        out = Any[]
        for a in x.args
            y = _tidy(a, c)
            (y === nothing || y isa Bool) && continue
            y isa Expr && y.head == :block ? append!(out, y.args) : push!(out, y)
            _returns(out[end]) && break          # nothing after it is reached
        end
        return length(out) == 1 ? out[1] : Expr(:block, out...)
    elseif h == :macrocall
        return _macro_symbol(x.args[1]) in (Symbol("@inbounds"), Symbol("@inline"), Symbol("@fastmath")) ?
            _tidy(x.args[end], c) : x
    elseif h == :. && length(x.args) == 2 && x.args[2] isa QuoteNode
        a, name = _tidy(x.args[1], c), x.args[2].value
        return a in c.strip || a === :aggregates || name in c.fields ? name : Expr(:., a, x.args[2])
    elseif h in (:if, :elseif)
        cond = _tidy(x.args[1], c)
        cond === true && return _tidy(x.args[2], c)
        cond === false && return length(x.args) == 3 ? _tidy(x.args[3], c) : nothing
        return Expr(:if, cond, map(a -> _tidy(a, c), x.args[2:end])...)
    elseif h in (:&&, :||)
        a = _tidy(x.args[1], c)
        a isa Bool && return a == (h == :&&) ? _tidy(x.args[2], c) : nothing_or(h)
        b = x.args[2]
        b = b isa Expr && b.head == :return ? Expr(:return, _tidy(b.args[1], c)) : _tidy(b, c)
        if b isa Expr && b.head in (:return, :(=), :break, :continue)
            return Expr(:if, h == :&& ? a : _negate(a), b)
        end
        b isa Bool && return b == (h == :&&) ? a : b
        return Expr(h, a, b)
    elseif h == :return
        return Expr(:return, _tidy(x.args[1], c))
    elseif h == :(::)
        return _tidy(x.args[1], c)
    elseif h == :(=)
        if x.args[1] isa Symbol && _is_type(x.args[2])
            push!(c.types, x.args[1])
            return nothing
        end
        y = _tidy(x.args[2], c)
        y isa Expr && y.head == :call && :undef in y.args && return nothing
        return Expr(:(=), _tidy(x.args[1], c), y)
    elseif h == :call
        return _tidy_call(x, c)
    end
    Expr(h, map(a -> _tidy(a, c), x.args)...)
end
_returns(x) = x isa Expr && (x.head == :return || x.head == :block && !isempty(x.args) && _returns(x.args[end]) ||
                            x.head == :if && length(x.args) == 3 && _returns(x.args[2]) && _returns(x.args[3]))
nothing_or(h) = h == :||          # `true || x` is true, `false && x` is false
_negate(x) = x isa Expr && x.head == :call && length(x.args) == 3 && x.args[1] in (:(==), :(!=)) ?
    Expr(:call, x.args[1] == :(==) ? :(!=) : :(==), x.args[2], x.args[3]) : Expr(:call, :!, x)

_const_string(x, c) = x
function _const_string(x::Symbol, c)
    mod = parentmodule(c.f)
    isdefined(mod, x) && isconst(mod, x) && getfield(mod, x) isa String ? getfield(mod, x) : x
end
_minus(x) = x isa Expr && x.head == :call && x.args[1] == :- && length(x.args) == 2 ? x.args[2] :
    x isa Number ? -x : Expr(:call, :-, x)
function _tidy_call(x, c)
    f = x.args[1]
    f in (:zero, :one) && return f === :zero ? 0 : 1
    if f isa Symbol && any(a -> a isa Symbol && a in c.model, x.args[2:end])
        g = _lookup(c.f, f)
        given = reduce(vcat, [a isa Expr && a.head == :parameters ? a.args : [a] for a in x.args[2:end]])
        args = map(a -> a isa Symbol && a in c.model ? a : _tidy(a, c), given)
        if g isa Function
            push!(c.calls, (f, g, args))
            return f
        end
        return Expr(:call, f, filter(a -> !(a in c.drop), args)...)
    end
    args = Any[_tidy(a, c) for a in x.args[2:end]]
    f = f isa Expr ? _tidy(f, c) : f
    f in (:(===), :(!==)) && args == [:nothing, :nothing] && return f === :(===)
    if f in (:(==), :(!=)) && length(args) == 2
        a, b = map(a -> _const_string(a, c), args)
        a isa String && b isa String && return (a == b) == (f === :(==))
    end
    f in (:zeros, :ones) && length(args) > 1 && args[1] in c.types && popfirst!(args)
    f === :! && args[1] isa Bool && return !args[1]
    (f in (:convert, :oftype) && length(args) == 2) && return args[2]
    (f in c.types || f in (:float, :Float64)) && length(args) == 1 && return args[1]
    f === :- && length(args) == 1 && args[1] isa Expr && args[1].head == :call && args[1].args[1] == :- &&
        length(args[1].args) == 3 && args[1].args[2] isa Expr && args[1].args[2] == Expr(:call, :exp, args[1].args[2].args[end]) &&
        args[1].args[3] == 1 && return Expr(:call, :-, 1, args[1].args[2])        # -(exp(x) - 1)
    f === :expm1 && return Expr(:call, :-, Expr(:call, :exp, args[1]), 1)
    f === :- && length(args) == 1 && return _minus(args[1])
    if f === :*
        filter!(a -> a !== 1, args)
        isempty(args) && return 1
        length(args) == 1 && return args[1]
    end
    # the data are not worth naming in what is left of a call
    f isa Symbol && !Base.isoperator(f) && (args = filter(a -> !(a isa Symbol && a in c.drop), args))
    Expr(:call, f, args...)
end

# Leave out variables that are set and never used.
_count(x, s) = x === s
_count(x::Expr, s) = sum(a -> _count(a, s), x.args; init=0)
_unused(x, all) = x isa Expr && x.head == :(=) && x.args[1] isa Symbol && _count(all, x.args[1]) == 1
_drop_unused(x, all=x) = x
_drop_unused(x::Expr, all=x) = Expr(x.head, [_drop_unused(a, all) for a in x.args if x.head != :block || !_unused(a, all)]...)

# An expression in one line. `:if` is written "a if c, else b".
function _show_expr(x)
    s = replace(string(_flat(x)), r"\s*\n\s*" => " ")
    s = replace(s, r"(\bfor |, )(\w+) = (?=[^=,\]]*(?::|eachindex))" => s"\1\2 in ")
    _single_brackets(replace(s, r"var\"((?:[^\"\\]|\\.)*)\"" => t -> replace(t[5:prevind(t, end)], "\\\"" => "\"")))
end
# "((a + b))" as "(a + b)"
function _single_brackets(s)
    c, open, pair = collect(s), Int[], Dict{Int,Int}()
    for (i, ch) in enumerate(c)
        ch == '(' ? push!(open, i) : ch == ')' && !isempty(open) && (pair[pop!(open)] = i)
    end
    drop = Set{Int}()
    for (i, j) in pair
        get(pair, i + 1, 0) == j - 1 && j > i + 1 && push!(drop, i, j)
    end
    String([ch for (i, ch) in enumerate(c) if !(i in drop)])
end
_flat(x) = x
_flat(x::Expr) = x.head == :if && length(x.args) == 3 ?
    Symbol("(", _show_expr(x.args[2]), " if ", _show_expr(x.args[1]), ", else ", _show_expr(x.args[3]), ")") :
    Expr(x.head, map(_flat, x.args)...)

# Lines for a function's body; the value is written as `name = ...`.
_simple(x) = !(x isa Expr) || !(x.head in (:block, :for, :while, :return)) && all(_simple, x.args)
_is_named(x) = x isa Expr && x.head == :tuple && length(x.args) == 1 && x.args[1] isa Expr && x.args[1].head == :parameters
function _body_lines!(out, x, name, pad, last; ladder=false)
    line(s) = push!(out, pad * s)
    if name == "shared" && last && _is_named(x)
        for a in x.args[1].args
            k, v = a isa Expr && a.head == :kw ? a.args : (a, a)
            _simple(v) ? line("shared.$k = $(_show_expr(v))") : _body_lines!(out, v, "shared.$k", pad, true)
        end
    elseif x isa Expr && x.head == :block
        for (k, a) in enumerate(x.args)
            _body_lines!(out, a, name, pad, last && k == length(x.args))
        end
    elseif x isa Expr && x.head == :return
        _simple(x.args[1]) && !_is_named(x.args[1]) ? line("$name = $(_show_expr(x.args[1]))") : _body_lines!(out, x.args[1], name, pad, true)
    elseif x isa Expr && x.head == :if && !(!ladder && last && length(x.args) == 3 && all(_simple, x.args) && length(_show_expr(x)) < 70)
        inner = String[]
        _body_lines!(inner, x.args[2], name, "", last)
        if length(x.args) == 2 && length(inner) == 1
            line("$(inner[1]) if $(_show_expr(x.args[1]))")
        else
            line("if $(_show_expr(x.args[1]))")
            append!(out, string.(pad, "    ", inner))
            if length(x.args) == 3 && x.args[3] !== nothing
                rest = x.args[3]
                if rest isa Expr && rest.head == :if && length(rest.args) == 3
                    from = length(out) + 1
                    _body_lines!(out, rest, name, pad, last; ladder=true)
                    out[from] = pad * "else " * out[from][length(pad)+1:end]
                else
                    line("else")
                    _body_lines!(out, rest, name, pad * "    ", last)
                end
            end
        end
    elseif x isa Expr && x.head == :for
        ranges = x.args[1].head == :block ? x.args[1].args : [x.args[1]]
        line("for " * join((replace(_show_expr(r), " = " => " in "; count=1) for r in ranges), ", "))
        _body_lines!(out, x.args[2], name, pad * "    ", false)
    elseif x === nothing || x isa Bool
        nothing
    elseif x isa Expr && x.head == :(=) && x.args[1] isa Symbol && !_simple(x.args[2])
        _body_lines!(out, x.args[2], string(x.args[1]), pad, true)
    elseif x isa Expr && x.head in (:(=), :+=, :*=, :-=, :/=)
        line(_show_expr(x))
    elseif last
        x === Symbol(name) || line("$name = $(_show_expr(x))")
    else
        line(_show_expr(x))
    end
    out
end

# Put the arguments of a call in place of the names the function gives them.
_rename(x, sub) = x
_rename(x::Symbol, sub) = get(sub, x, x)
_rename(x::Expr, sub) = x.head == :. && length(x.args) == 2 && x.args[2] isa QuoteNode ?
    Expr(:., _rename(x.args[1], sub), x.args[2]) :
    x.head == :kw ? Expr(:kw, x.args[1], _rename(x.args[2], sub)) : Expr(x.head, map(a -> _rename(a, sub), x.args)...)

# `f` and the functions it hands the parameters to, one after the other. `model` and `data` are
# the positions of those arguments. Functions named in `skip` are not followed.
_call_formula(label, f, args; kw...) = _formula(f, label; call=args, kw...)
function _formula(f, name; call=nothing, nargs=nothing, model=1, data=2, most=40, skip=())
    out, seen, todo = String[], Set{Any}(), Any[(name, f, call)]
    while !isempty(todo)
        label, g, args = popfirst!(todo)
        n = args === nothing ? nargs : count(a -> !(a isa Expr && a.head == :kw), args)
        (g, n) in seen && continue
        push!(seen, (g, n))
        def = _definition(g, n)
        def === nothing && continue
        if args === nothing
            m, d = def.args[model], length(def.args) >= data ? def.args[data] : Symbol("")
            body, more = def.body, Symbol[]
        else
            m, d = :model, :data
            sub = copy(def.defaults)
            merge!(sub, Dict{Symbol,Any}(a.args[1] => a.args[2] for a in args if a isa Expr && a.head == :kw))
            merge!(sub, Dict{Symbol,Any}(a => v for (a, v) in zip(def.args, filter(a -> !(a isa Expr && a.head == :kw), args)) if a !== Symbol("")))
            body = _rename(def.body, sub)
            more = filter(a -> a isa Symbol, args)
        end
        c = _Tidy(g, [m; d; :model; :data; more], [m, :model]; drop=[m, d, :model, :data])
        x = _drop_unused(_tidy(_rename(body, Dict{Symbol,Any}(m => :model, d => :data)), c))
        lines = _body_lines!(String[], x, string(label), "", true)
        filter!(!=("$label = $label"), lines)
        append!(out, lines)
        append!(todo, [call for call in c.calls if !(call[1] in skip) &&
                       (_count(x, call[1]) > 0 || any(o -> any(a -> _count(a, call[1]) > 0, o[3]), c.calls))])
    end
    length(out) > most ? [out[1:most]; "… and $(length(out) - most) more lines"] : out
end

# A rate as written in `@transitions`: a name, or an expression of its own.
function _rate_formula(text, f, name)
    x = Meta.parse(text; raise=false)
    x isa Symbol && return (g = nameof(f) === x ? f : _lookup(f, x); g isa Function ? _formula(g, name; nargs=nothing) : String[])
    m, d = :model, :data
    if x isa Expr && x.head == :->
        args = x.args[1] isa Expr ? map(_arg_name, x.args[1].args) : [_arg_name(x.args[1])]
        m, d = args[1], length(args) > 1 ? args[2] : :data
        x = x.args[2]
    end
    c = _Tidy(f, [m, d, :model, :data], [m])
    out = _body_lines!(String[], _tidy(_rename(x, Dict{Symbol,Any}(m => :model, d => :data)), (push!(c.model, :model); c)), "rate", "", true)
    # `(model, data, i, t) -> f(model, data, i, t)` says no more than `f` does
    length(c.calls) == 1 && out == ["rate = $(c.calls[1][1])"] && empty!(out)
    for (label, g, _) in c.calls
        append!(out, _formula(g, string(label)))
    end
    # nothing to add when it is the label already
    length(out) == 1 && isempty(c.calls) ? String[] : out
end
