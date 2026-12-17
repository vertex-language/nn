package nn

/// Translates the names a model asks for into the names a file uses, for a
/// format whose names differ.
///
/// A rule matches whole dotted parts from the start of a name, and `{}`
/// matches any one part, such as a layer number. What follows the match, such
/// as `.weight`, is kept. The rule with the most parts wins, whatever the
/// order, and a name no rule matches is used as it is.
///
/// ```vertex
/// let names = NameMap.new(&[
///     ("model.embed_tokens", "token_embd"),
///     ("model.layers.{}.mlp.up_proj", "blk.{}.ffn_up"),
/// ])
/// names.apply("model.layers.3.mlp.up_proj.weight")       // "blk.3.ffn_up.weight"
/// ```
@derive(Clone, Debug)
public struct NameMap {
    rules: Vec<(string, string)>
}

implement NameMap {
    public func new(rules: &[(&string, &string)]) -> NameMap {
        var out: Vec<(string, string)> = Vec.withCapacity(rules.len())
        for (from, to) in rules {
            let (a, b) = (holes(from), holes(to))
            if a != b {
                panic("nn: name rule {:?} has {} {{}} and {:?} has {}", from, a, to, b)
            }
            out.push((String.from(*from), String.from(*to)))
        }
        NameMap { rules: out }
    }

    public func apply(&self, name: &string) -> string {
        let parts: Vec<&string> = name.split(".").collect()
        var best: Option<(uint, string)> = None
        for (from, to) in &self.rules {
            let pattern: Vec<&string> = from.split(".").collect()
            if pattern.len() > parts.len() {
                continue
            }
            if let Some((n, _)) = &best {
                if *n >= pattern.len() {
                    continue
                }
            }
            if let Some(s) = rewrite(&parts[..], &pattern[..], to.asStr()) {
                best = Some((pattern.len(), s))
            }
        }
        match best {
            Some((_, s)) => s
            None => String.from(name)
        }
    }
}

func holes(s: &string) -> uint {
    s.split(".").filter(func(p) { *p == "{}" }).count()
}

/// `parts` with its first `pattern.len()` parts replaced by `to`, if they
/// match.
func rewrite(parts: &[&string], pattern: &[&string], to: &string) -> Option<string> {
    var filled: Vec<&string> = Vec.new()
    for i in 0..pattern.len() {
        if pattern[i] == "{}" {
            filled.push(parts[i])
        } else if pattern[i] != parts[i] {
            return None
        }
    }
    var out = String.new()
    var next: uint = 0
    for p in to.split(".") {
        if !out.isEmpty() {
            out.pushStr(".")
        }
        if p == "{}" {
            out.pushStr(filled[next])
            next += 1
        } else {
            out.pushStr(p)
        }
    }
    for p in &parts[pattern.len()..] {
        out.pushStr(".")
        out.pushStr(*p)
    }
    Some(out)
}
