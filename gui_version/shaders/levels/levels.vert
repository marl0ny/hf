#if __VERSION__ <= 120
attribute vec4 position;
varying vec2 UV;
varying float INTENSITY;
#else
in vec4 position;
out highp vec2 UV;
out highp float INTENSITY;
#endif
void main() {
    gl_Position = vec4(position.xyz, 1.0);
    UV = position.xy/2.0 + vec2(0.5, 0.5);
    INTENSITY = position.a;
}
