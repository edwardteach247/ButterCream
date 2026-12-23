### The mod's menu (F2) in Spanish of Latin America. The # notes, and what each line is, are in ../en/menu.ftl.
### No one who speaks it has checked it yet.
### It has only what is said otherwise than in Spain: the rest comes from ../es-ES/menu.ftl.

## Titles

language-name = Español (Latinoamérica)
title-menu = TECLADO Y MOUSE
title-phone = CELULAR TÁCTIL
title-changes = TECLADO Y MOUSE: TECLAS CAMBIADAS

## Tabs

tab-mouse = MOUSE / CÁMARA
tab-steering = MANEJO

## Categories of the key bindings: the headings in the list, in capitals there

section-car = Autos / motos / bicis / barcos
section-phone = Celular

## The buttons above the list, one for each category

chip-car = Auto / Moto / Barco
chip-phone = Celular

## Rows: General

bind-gadgets = Binoculares / linterna / caña de pescar
bind-glasses = Ponerse / quitarse los lentes
bind-shop-up = Estilo anterior  (tatuajes, barbería)
bind-shop-down = Estilo siguiente  (tatuajes, barbería)

## Rows: On foot

bind-middle-finger-foot = Dedo medio  (apuntando a alguien)

## Rows: Combat

bind-tag-target = Marcar objetivo  (binoculares)

## Rows: Vehicle general

bind-mouse-steer = Manejar con el mouse  (mantener)

## Rows: Cars / bikes / boats

bind-lean-forward = Inclinarse hacia adelante
bind-middle-finger = Dedo medio
bind-horn = Bocina

## Rows: Aircraft (planes and helicopters)

bind-pitch-forward = Bajar la nariz
bind-pitch-back = Subir la nariz

## Rows: Cellphone

bind-phone = Usar el celular
bind-phone-mouse = Usar con el mouse  (mantener / clic)
bind-photo-zoom-in = Acercar  (cámara del celular, modo foto)
bind-photo-zoom-out = Alejar  (cámara del celular, modo foto)
bind-photo-filter-left = Filtro anterior  (celular, modo foto)
bind-photo-filter-right = Filtro siguiente  (celular, modo foto)
bind-phone-up = Celular: arriba
bind-phone-down = Celular: abajo / TV: bajar volumen
bind-phone-left = Celular: izquierda
bind-phone-right = Celular: derecha

## The list of keys

list-no-file = No se pudieron leer las teclas.
reset-all-again = Presiona otra vez para restablecer todo

## Help at the bottom for what the mouse is on

help-keys = Haz clic en una tecla y presiona la nueva. El + añade una segunda.

## What the menu says at the bottom after a change

note-all-to-default = Todas las teclas predeterminadas se restablecieron.
note-file-changed = El archivo de teclas cambió mientras tanto; no se guardó nada.
note-not-saved = No se guardó: { $error }
note-mouse-sensitivity = Sensibilidad del mouse: { $value }.
note-scope-follows = Sensibilidad con zoom: sigue la del mouse.
note-phone-step = Distancia por paso en el celular: { $value }.
note-phone-opacity = Opacidad del punto en el celular: { $value }.
note-steer-car = Dirección de los autos: { $value }.

## Settings: headings

group-phone = CELULAR
group-cars = AUTOS

## Settings: what is chosen from

choice-mouse-camera = Cámara  (mantener: manejar)

## Settings: the name of each

set-mouse = Sensibilidad del mouse
set-scope-about = Miras, visores y binoculares. Restabl.: sigue la sensibilidad del mouse.
set-phone-step = Celular: distancia por paso
set-phone-speed = Celular: velocidad del punto
set-phone-speed-about = Cuánto hay que mover el mouse. Más bajo = más rápido.
set-dot-opacity = Celular: opacidad del punto
set-dot-color = Celular: color del punto
set-dot-color-about = Tu dedo en el celular. (bindings.ini admite cualquier color hexadecimal)
set-phone-mouse = Celular con el mouse
set-phone-mouse-about = Táctil: el mouse es tu dedo. Trackball: mantén su tecla y mueve.
set-invert-about = Empujar el mouse hacia adelante hace mirar hacia abajo.
set-toggle-aim-about = Presiona una vez para apuntar y otra para dejarlo. En el juego, deja Aiming en Hold.
set-toggle-interact-about = Presiona una vez para fijar a alguien y otra para soltarlo. Deja Interact en Hold.
set-car-mouse = Mouse en autos
set-car-mouse-about = Lo que hace el mouse solo; su tecla está en la pestaña Teclas. La cámara te sigue.
set-car-speed = Auto: sensibilidad de la dirección
set-car-returns = Auto: la cámara vuelve atrás
set-boat-mouse = Mouse en barcos
set-bike-mouse = Mouse en motos y bicis
set-bike-lean = Moto y bici: inclinarse con el mouse
set-bike-lean-about = Tira para ir hacia atrás, empuja para ir hacia adelante. La postura se mantiene.
set-plane-mouse = Mouse en aviones
set-plane-axes = Avión: mouse a izquierda y derecha
set-plane-axes-about = El alabeo inclina las alas, la guiñada gira la nariz.
set-helicopter-mouse = Mouse en helicópteros
set-helicopter-axes = Helicóptero: mouse a izquierda y derecha
set-helicopter-axes-about = El alabeo lo inclina hacia un lado, la guiñada gira la nariz.
set-vehicle-mouse-about = Lo que hace el mouse solo; al mantener la tecla hace lo otro.
set-vehicle-speed-about = La velocidad a la que dirige el mouse. Por defecto, 50 %.
set-vehicle-returns-about = Tras 3 s sin mover el mouse, como en GTA 5. Con control: siempre.
set-aircraft-invert-about = Sí: empujar el mouse hacia adelante sube la nariz. No: la baja.

## The LAB tab

set-analog-about = WASD según la pulsación: caminar, acelerar, frenar, girar. Necesita abiv1.dll.

## The page that asks about default keys an update changed

changes-title = { $count ->
    [one] Esta actualización cambió una tecla predeterminada
   *[other] Esta actualización cambió { $count } teclas predeterminadas
}
changes-intro = Elige en cada caso si usas la nueva o te quedas con la tuya. Nada cambia hasta que presiones Aplicar.
changes-not-saved = No se guardó: { $error }. La pregunta volverá en el próximo inicio.
changes-native-off = No se guardó: el teclado y el mouse del mod están desactivados.

## Defaults that an update changed

change-vehicle-menu-why = Estaba en Y porque compartía ajuste con la radio a pie, donde Q sirve para ponerse a cubierto. Ahora los ajustes van por separado y Q queda más a mano al manejar.
change-aircraft-guns-why = Pasan a Space para que puedas disparar mientras mantienes el botón izquierdo del mouse, que dirige aviones y helicópteros.
change-vehicle-duck-why = No tenía tecla. Mantén X en un auto para agacharte en el asiento, como en GTA 5 para PC.

## The warning page: settings of the game that break the mod

warning-game = { $count ->
    [one] 1 ajuste del juego no está en su valor por defecto y afectará los controles
   *[other] { $count } ajustes del juego no están en su valor por defecto y afectarán los controles
}
warning-analog-help = No se encontró abiv1.dll, así que las teclas funcionan como teclas normales. Instala Universal Analog Plugin (github.com/AnalogSense/universal-analog-plugin) en C:\Program Files\WootingAnalogPlugins, o pon su abiv1.dll junto a native_input.dll, y reinicia. O desactívalo en F2 > LAB.
