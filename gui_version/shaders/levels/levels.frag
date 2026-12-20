/* Make a texture have a uniform rgba color.*/
#if (__VERSION__ >= 330) || (defined(GL_ES) && __VERSION__ >= 300)
#define texture2D texture
#else
#define texture texture2D
#endif

#if (__VERSION__ > 120) || defined(GL_ES)
precision highp float;
#endif
    
#if __VERSION__ <= 120
varying vec2 UV;
varying float INTENSITY;
#define fragColor gl_FragColor
#else
in vec2 UV;
in float INTENSITY;
out vec4 fragColor;
#endif

uniform vec4 color;

void main() {
    fragColor = INTENSITY*vec4(color.rgb, 1.0);
}
