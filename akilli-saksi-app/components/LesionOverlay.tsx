import { useState } from 'react';
import { Image, Pressable, Text, View, type LayoutChangeEvent } from 'react-native';
import Svg, { G, Path, Rect } from 'react-native-svg';
import { useTheme } from '../constants/theme';
import { jet, type LesionLocalization } from '../lib/lesionLocalization';

const MAX_HEIGHT = 420;

function Toggle({ label, value, onChange }: { label: string; value: boolean; onChange: (v: boolean) => void }) {
  const { colors } = useTheme();
  return <Pressable accessibilityRole="switch" accessibilityState={{ checked: value }} accessibilityLabel={label} onPress={() => onChange(!value)}
    style={{ paddingVertical: 9, paddingHorizontal: 12, borderRadius: 3, borderWidth: 1, borderColor: value ? colors.emerald : colors.border, backgroundColor: value ? colors.emerald : 'transparent' }}>
    <Text style={{ fontSize: 13, color: value ? colors.bg : colors.text }}>{label}</Text>
  </Pressable>;
}

export function affectedText(l: Pick<LesionLocalization, 'affectedPercent' | 'suppressed'> & { tentative?: boolean }) {
  if (l.suppressed) return 'Model bu yaprağı belirgin biçimde sağlıklı buldu; lezyon bölgesi çizilmedi.';
  if (l.affectedPercent < 0.1) return 'Belirgin lezyon bölgesi bulunamadı.';
  if (l.tentative) return 'Model bu yaprağı sağlıklıya yakın buldu ama emin değil.';
  return `Etkilenen alan: %${(Math.round(l.affectedPercent * 10) / 10).toLocaleString('tr-TR')}`;
}

export default function LesionOverlay({ uri, localization: l }: { uri: string; localization: LesionLocalization }) {
  const { colors, ui } = useTheme();
  const [width, setWidth] = useState(0);
  const [lesions, setLesions] = useState(!l.tentative);
  const [heat, setHeat] = useState(false);
  const height = width ? Math.min(width * l.height / l.width, MAX_HEIGHT) : 0;
  const shown = { w: height * l.width / l.height, h: height };
  const unit = shown.w ? l.width / shown.w : 1; // viewBox units per screen point
  const cellW = l.width / l.gridWidth, cellH = l.height / l.gridHeight;
  return <View style={{ gap: 10 }}>
    <View onLayout={(e: LayoutChangeEvent) => setWidth(e.nativeEvent.layout.width)} style={{ width: '100%', alignItems: 'center' }}>
      {!!width && <View style={{ width: shown.w, height: shown.h }}>
        <Image source={{ uri }} resizeMethod="resize" resizeMode="stretch" style={{ position: 'absolute', width: shown.w, height: shown.h, borderRadius: 4 }} accessibilityLabel="Analiz edilen yaprak" />
        <Svg width={shown.w} height={shown.h} viewBox={`0 0 ${l.width} ${l.height}`} preserveAspectRatio="none" style={{ position: 'absolute' }} accessibilityLabel="Lezyon bölgeleri">
          {heat && <G opacity={0.45}>{l.cam.map((v, i) => {
            const [r, g, b] = jet(v);
            return <Rect key={i} x={(i % l.gridWidth) * cellW} y={Math.floor(i / l.gridWidth) * cellH} width={cellW + 0.5} height={cellH + 0.5} fill={`rgb(${r},${g},${b})`} />;
          })}</G>}
          {lesions && !l.suppressed && <>
            <Path d={l.lesionPath} fill="#ff3b30" fillOpacity={0.35} />
            <Path d={l.outlinePath} stroke="#ff3b30" strokeWidth={1.5 * unit} fill="none" />
            {l.boxes.slice(0, 12).map((b, i) => <Rect key={i} x={b.x} y={b.y} width={b.w} height={b.h} stroke="#ffd60a" strokeWidth={1.5 * unit} fill="none" />)}
          </>}
        </Svg>
      </View>}
    </View>
    <View style={{ flexDirection: 'row', gap: 8, flexWrap: 'wrap' }}>
      <Toggle label={l.tentative ? 'Şüpheli bölgeler' : 'Lezyonlar'} value={lesions} onChange={setLesions} />
      <Toggle label="Isı haritası" value={heat} onChange={setHeat} />
    </View>
    <Text style={ui.heading}>{affectedText(l)}</Text>
    {l.tentative && <Text style={ui.body}>Renk farkı olan bazı bölgeler var; bunlar ışık, damar veya arka plan da olabilir. Görmek için “Şüpheli bölgeler”e dokun. Daha net sonuç için tek bir yaprağı sade bir zeminde, gün ışığında yeniden çek.</Text>}
    <Text style={{ color: colors.muted, fontSize: 12, lineHeight: 18 }}>
      Kırmızı bölgeler, yaprağın sağlıklı yeşilinden sapan ve modelin dikkat haritasıyla örtüşen alanlardır; sarı kutular bu bölgeleri gösterir. Isı haritası modelin karar verirken en çok baktığı yerleri gösterir. Oran yaprak alanına göre yaklaşık bir ölçümdür; gölge, yansıma ve doğal sararma sonucu etkileyebilir, kesin teşhis değildir.
    </Text>
    <Text style={{ color: colors.dim, fontSize: 11 }}>Bölge analizi cihazda yapıldı · {Math.round(l.ms)} ms</Text>
  </View>;
}
