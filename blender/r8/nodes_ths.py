"""A small node graph builder for procedural materials (Revision 8, tiles, slab, horizon, tunnel).
Every operation returns an output socket; numbers are turned into Value nodes when needed."""
import bpy, math

TAU = 2 * math.pi


class G:
    def __init__(self, nt):
        self.nt = nt; self.x = 0

    def node(self, kind, **props):
        n = self.nt.nodes.new(kind); n.location = (self.x, 0); self.x += 40
        for k, v in props.items(): setattr(n, k, v)
        return n

    def s(self, v):
        """socket or constant -> socket"""
        if isinstance(v, (int, float)):
            n = self.node("ShaderNodeValue"); n.outputs[0].default_value = float(v); return n.outputs[0]
        return v

    def _set(self, inp, v):
        if isinstance(v, (int, float)): inp.default_value = float(v)
        elif isinstance(v, (tuple, list)): inp.default_value = tuple(v) if len(inp.default_value) == len(v) else (*v, 1.0)
        else: self.nt.links.new(v, inp)

    def math(self, op, a, b=0.0, c=0.0, clamp=False):
        n = self.node("ShaderNodeMath", operation=op, use_clamp=clamp)
        self._set(n.inputs[0], a); self._set(n.inputs[1], b)
        if len(n.inputs) > 2: self._set(n.inputs[2], c)
        return n.outputs[0]

    def add(self, a, b): return self.math("ADD", a, b)
    def sub(self, a, b): return self.math("SUBTRACT", a, b)
    def mul(self, a, b): return self.math("MULTIPLY", a, b)
    def div(self, a, b): return self.math("DIVIDE", a, b)
    def mn(self, a, b): return self.math("MINIMUM", a, b)
    def mx(self, a, b): return self.math("MAXIMUM", a, b)
    def abs(self, a): return self.math("ABSOLUTE", a)
    def fract(self, a): return self.math("FRACT", a)
    def floor(self, a): return self.math("FLOOR", a)
    def cos(self, a): return self.math("COSINE", a)
    def sin(self, a): return self.math("SINE", a)
    def pw(self, a, b): return self.math("POWER", a, b)
    def sqrt(self, a): return self.math("SQRT", a)
    def madd(self, a, b, c): return self.math("MULTIPLY_ADD", a, b, c)
    def mod(self, a, b): return self.math("FLOORED_MODULO", a, b)

    def mrange(self, v, a0, a1, b0=0.0, b1=1.0, interp="LINEAR", clamp=True):
        n = self.node("ShaderNodeMapRange", interpolation_type=interp, clamp=clamp)
        self._set(n.inputs["Value"], v); self._set(n.inputs["From Min"], a0); self._set(n.inputs["From Max"], a1)
        self._set(n.inputs["To Min"], b0); self._set(n.inputs["To Max"], b1)
        return n.outputs["Result"]

    def smooth(self, v, a0, a1): return self.mrange(v, a0, a1, 0.0, 1.0, "SMOOTHSTEP")

    def sep(self, vec):
        n = self.node("ShaderNodeSeparateXYZ"); self._set(n.inputs[0], vec); return n.outputs[0], n.outputs[1], n.outputs[2]

    def comb(self, x, y, z):
        n = self.node("ShaderNodeCombineXYZ"); self._set(n.inputs[0], x); self._set(n.inputs[1], y); self._set(n.inputs[2], z)
        return n.outputs[0]

    def uv(self, name=""):
        n = self.node("ShaderNodeUVMap"); n.uv_map = name; return n.outputs[0]

    def objco(self):
        return self.node("ShaderNodeTexCoord").outputs["Object"]

    def torus(self, u, v, ru, rv, off=(0.0, 0.0, 0.0, 0.0)):
        """Periodic 4D coordinates: u and v in tile units (period 1) on a flat torus. Features along u are about
        1/(TAU*ru) tiles apart at noise scale 1. off: per call offsets (sockets or numbers)."""
        a = self.mul(u, TAU); b = self.mul(v, TAU)
        x = self.add(self.mul(self.cos(a), ru), off[0]); y = self.add(self.mul(self.sin(a), ru), off[1])
        z = self.add(self.mul(self.cos(b), rv), off[2]); w = self.add(self.mul(self.sin(b), rv), off[3])
        return self.comb(x, y, z), w

    def noise4(self, vec, w, scale=1.0, detail=4.0, rough=0.5, lac=2.0, distort=0.0, out="Fac"):
        n = self.node("ShaderNodeTexNoise", noise_dimensions="4D")
        self._set(n.inputs["Vector"], vec); self._set(n.inputs["W"], w); self._set(n.inputs["Scale"], scale)
        self._set(n.inputs["Detail"], detail); self._set(n.inputs["Roughness"], rough); self._set(n.inputs["Lacunarity"], lac)
        self._set(n.inputs["Distortion"], distort)
        return n.outputs[out]

    def noise3(self, vec, scale=1.0, detail=4.0, rough=0.5, lac=2.0, distort=0.0, out="Fac"):
        n = self.node("ShaderNodeTexNoise", noise_dimensions="3D")
        self._set(n.inputs["Vector"], vec); self._set(n.inputs["Scale"], scale)
        self._set(n.inputs["Detail"], detail); self._set(n.inputs["Roughness"], rough); self._set(n.inputs["Lacunarity"], lac)
        self._set(n.inputs["Distortion"], distort)
        return n.outputs[out]

    def vor4(self, vec, w, scale=1.0, feature="F1", out="Distance", rand=1.0, metric="EUCLIDEAN"):
        n = self.node("ShaderNodeTexVoronoi", voronoi_dimensions="4D", feature=feature, distance=metric)
        self._set(n.inputs["Vector"], vec); self._set(n.inputs["W"], w); self._set(n.inputs["Scale"], scale)
        self._set(n.inputs["Randomness"], rand)
        return n.outputs[out]

    def vor3(self, vec, scale=1.0, feature="F1", out="Distance", rand=1.0):
        n = self.node("ShaderNodeTexVoronoi", voronoi_dimensions="3D", feature=feature)
        self._set(n.inputs["Vector"], vec); self._set(n.inputs["Scale"], scale); self._set(n.inputs["Randomness"], rand)
        return n.outputs[out]

    def white(self, vec, out="Value"):
        """deterministic random 0..1 of a 3D cell id"""
        n = self.node("ShaderNodeTexWhiteNoise", noise_dimensions="3D"); self._set(n.inputs["Vector"], vec)
        return n.outputs[out]

    def mix(self, f, a, b):
        """mix of two floats: a*(1-f) + b*f"""
        n = self.node("ShaderNodeMix", data_type="FLOAT", clamp_factor=True)
        self._set(n.inputs[0], f); self._set(n.inputs[2], a); self._set(n.inputs[3], b)
        return n.outputs[0]

    def mixc(self, f, a, b):
        n = self.node("ShaderNodeMix", data_type="RGBA", clamp_factor=True)
        self._set(n.inputs[0], f); self._set(n.inputs[6], a); self._set(n.inputs[7], b)
        return n.outputs[2]

    def rgb(self, r, g, b):
        return self.comb(r, g, b)

    def vadd(self, a, b):
        n = self.node("ShaderNodeVectorMath", operation="ADD"); self._set(n.inputs[0], a); self._set(n.inputs[1], b); return n.outputs[0]

    def vscale(self, a, s):
        n = self.node("ShaderNodeVectorMath", operation="SCALE"); self._set(n.inputs[0], a); self._set(n.inputs["Scale"], s); return n.outputs[0]

    def vmul(self, a, b):
        n = self.node("ShaderNodeVectorMath", operation="MULTIPLY"); self._set(n.inputs[0], a); self._set(n.inputs[1], b); return n.outputs[0]

    def emit_out(self, sock, strength=1.0):
        out = self.nt.nodes.get("Material Output") or self.node("ShaderNodeOutputMaterial")
        em = self.node("ShaderNodeEmission"); self._set(em.inputs[0], sock); em.inputs[1].default_value = strength
        self.nt.links.new(em.outputs[0], out.inputs["Surface"]); return em


def new_mat(name):
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.use_nodes = True; return m, G(m.node_tree)


def principled(m):
    return m.node_tree.nodes.get("Principled BSDF")
