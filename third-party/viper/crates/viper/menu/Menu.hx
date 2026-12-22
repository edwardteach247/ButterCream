// The VIper menu movie: draws a `viper::menu::View`. VIper calls `root.viper_set(...)` whenever the
// view (or the footer's key hints) changes and `root.viper_hide()` when the menu closes; the game
// draws the movie every frame by itself.
//
// Look: the viper-mods.com banner (banner.jpg + banner.alpha.z, packed as DefineBitsLossless2 by
// banner_lossless.py because the game's Scaleform strips JPEG/PNG decoders), a title bar, the
// "HOME > PLAYER" path line, translucent rows with a cyan-to-magenta highlight, a description box
// and key hints at the bottom.
//
// Build: ./build.sh (needs Haxe 4); the output is committed as menu.gfx / menu.swf. Preview with
// sample data: ./build.sh -D viper_preview_main (or _spawn), then open menu.swf in any SWF player.
//
// The game's AS3 verifier refuses large methods (error 1014): keep every method small, without
// break/continue and with few locals.

import flash.display.Bitmap;
import flash.display.BitmapData;
import flash.display.GradientType;
import flash.display.Graphics;
import flash.display.Loader;
import flash.display.Shape;
import flash.display.Sprite;
import flash.geom.Matrix;
import flash.text.Font;
import flash.text.TextField;
import flash.text.TextFieldAutoSize;
import flash.text.TextFormat;
import flash.text.TextFormatAlign;
import flash.events.Event;
import flash.net.URLRequest;

// Tektur (see Tektur-OFL.txt): Latin with Vietnamese, Greek and Cyrillic.
@:font("Tektur-Medium.ttf", " -~ -ſƒƠ-ơƯ-ưȘ-țˆ-ˇ˘-˝̀-̣́̃̉΄-ώЀ-џҐ-ґẠ-ỹ‐-‧‰‹-›€₴₽№™←-↓")
class MenuFont extends Font {}

@:font("Tektur-Bold.ttf", " -~ -ſƒƠ-ơƯ-ưȘ-țˆ-ˇ˘-˝̀-̣́̃̉΄-ώЀ-џҐ-ґẠ-ỹ‐-‧‰‹-›€₴₽№™←-↓")
class MenuFontBold extends Font {}

/** The banner (build.sh rewrites its SWF tag to DefineBitsLossless2 with its alpha channel). */
@:bitmap("banner.jpg")
class BannerData extends BitmapData {}

/** Colours and the drawing helpers every part uses. */
class Draw {
	public static inline var CYAN = 0x3FDCF5;
	public static inline var MAGENTA = 0xDE62F2;
	public static inline var VIOLET = 0xA98CFF;
	public static inline var TEXT = 0xF2F4FA;
	public static inline var DIM = 0x93A7BC;

	/** A closed polygon from x,y pairs (no fill begun or ended). */
	public static function poly(g:Graphics, p:Array<Float>, dx:Float, dy:Float) {
		g.moveTo(p[0] + dx, p[1] + dy);
		var i = 2;
		while (i < p.length) {
			g.lineTo(p[i] + dx, p[i + 1] + dy);
			i += 2;
		}
		g.lineTo(p[0] + dx, p[1] + dy);
	}

	/** A box with cut corners: `tl`, `tr`, `br`, `bl` are the cut sizes. */
	public static function box(x:Float, y:Float, w:Float, h:Float, tl:Float, tr:Float, br:Float, bl:Float):Array<Float> {
		return [x + tl, y, x + w - tr, y, x + w, y + tr, x + w, y + h - br, x + w - br, y + h, x + bl, y + h, x, y + h - bl, x, y + tl];
	}

	/** Starts a left-to-right gradient fill over `x .. x + w`. */
	public static function hgrad(g:Graphics, x:Float, y:Float, w:Float, h:Float, c1:Int, c2:Int, a1:Float, a2:Float) {
		var m = new Matrix();
		m.createGradientBox(w, h, 0, x, y);
		g.beginGradientFill(GradientType.LINEAR, [c1, c2], [a1, a2], [0, 255], m);
	}

	/** Fills a cut-corner box. */
	public static function fillBox(g:Graphics, b:Array<Float>, color:Int, alpha:Float) {
		g.beginFill(color, alpha);
		poly(g, b, 0, 0);
		g.endFill();
	}

	/** A cut-corner box's outline, `t` thick, as a gradient fill (outer path minus inner path). */
	public static function outline(g:Graphics, x:Float, y:Float, w:Float, h:Float, cut:Array<Float>, t:Float, c1:Int, c2:Int, alpha:Float) {
		hgrad(g, x, y, w, h, c1, c2, alpha, alpha);
		poly(g, box(x, y, w, h, cut[0], cut[1], cut[2], cut[3]), 0, 0);
		poly(g, box(x + t, y + t, w - 2 * t, h - 2 * t, cut[0] * 0.6, cut[1] * 0.6, cut[2] * 0.6, cut[3] * 0.6), 0, 0);
		g.endFill();
	}

	/** A neon outline: the line plus two faint wider ones around it. */
	public static function neon(g:Graphics, x:Float, y:Float, w:Float, h:Float, cut:Array<Float>, t:Float, c1:Int, c2:Int) {
		outline(g, x - 4, y - 4, w + 8, h + 8, cut, 3, c1, c2, 0.08);
		outline(g, x - 2, y - 2, w + 4, h + 4, cut, 2, c1, c2, 0.2);
		outline(g, x, y, w, h, cut, t, c1, c2, 1.0);
	}

	/** The two small "//" marks on a row's bottom edge. */
	public static function slashes(g:Graphics, x:Float, y:Float, color:Int) {
		fillBox(g, [x + 4, y, x + 9, y, x + 5, y + 5, x, y + 5], color, 0.8);
		fillBox(g, [x + 13, y, x + 18, y, x + 14, y + 5, x + 9, y + 5], color, 0.8);
	}

	/** A thick polyline. */
	public static function line(g:Graphics, p:Array<Float>, t:Float, color:Int, alpha:Float) {
		g.lineStyle(t, color, alpha);
		g.moveTo(p[0], p[1]);
		var i = 2;
		while (i < p.length) {
			g.lineTo(p[i], p[i + 1]);
			i += 2;
		}
		g.lineStyle();
	}
}

/** The text fields, in the menu's fonts. */
class Texts {
	static var medium:String;
	static var bold:String;

	public static function register() {
		Font.registerFont(MenuFont);
		Font.registerFont(MenuFontBold);
		medium = new MenuFont().fontName;
		bold = new MenuFontBold().fontName;
	}

	public static function make(parent:Sprite, isBold:Bool, size:Int, color:Int, align:TextFormatAlign):TextField {
		var t = new TextField();
		t.embedFonts = true;
		t.selectable = false;
		t.defaultTextFormat = new TextFormat(isBold ? bold : medium, size, color, null, null, null, null, null, align);
		// Set height here and never read `t.defaultTextFormat`: in the game's Scaleform,
		// TextField::defaultTextFormatGet dereferences a null ClassTextFormat pointer.
		t.height = size * 1.6;
		parent.addChild(t);
		return t;
	}

	/** Puts `s` in `t` at `x, y` (`w` wide). */
	public static function put(t:TextField, x:Float, y:Float, w:Float, s:String, color:Int) {
		t.x = x;
		t.y = y;
		t.width = w;
		t.text = s;
		t.textColor = color;
		t.visible = true;
	}
}

/**
 * One row of the list, in two layers: `back` (the row's box) under the moving highlight and
 * `front` (text, mark, chevron, switch) over it.
 */
class RowView {
	public static inline var W = 792.0;
	public static inline var H = 45.0;
	/** Where the label sits, and where it sits on the highlighted row (it slides there). */
	static inline var LABEL_X = 32.0;
	static inline var LABEL_HI_X = 42.0;

	public var back:Sprite;
	public var front:Sprite;
	var g:Graphics;
	var fg:Graphics;
	var label:TextField;
	var detail:TextField;
	var dot:Shape;
	var labelTarget = LABEL_X;

	public function new(parentBack:Sprite, parentFront:Sprite) {
		back = new Sprite();
		front = new Sprite();
		parentBack.addChild(back);
		parentFront.addChild(front);
		var s = new Shape();
		back.addChild(s);
		g = s.graphics;
		var f = new Shape();
		front.addChild(f);
		fg = f.graphics;
		label = Texts.make(front, false, 30, Draw.TEXT, TextFormatAlign.LEFT);
		detail = Texts.make(front, false, 26, Draw.VIOLET, TextFormatAlign.RIGHT);
		dot = new Shape();
		front.addChild(dot);
	}

	public function place(x:Float, y:Float) {
		back.x = front.x = x;
		back.y = front.y = y;
	}

	public function setVisible(on:Bool) {
		back.visible = front.visible = on;
	}

	/** `f`: kind, label, detail, mark (see `viper_set`). `snap`: no slide (a new page). */
	public function show(f:Array<String>, hi:Bool, snap:Bool) {
		g.clear();
		fg.clear();
		plain();
		var kind = f[0];
		var x = label.x;
		Texts.put(label, x, 3, W - 300, f.length > 1 ? f[1] : "", Draw.TEXT);
		label.width = label.textWidth + 8;
		labelTarget = hi ? LABEL_HI_X : LABEL_X;
		if (snap) label.x = labelTarget;
		mark(f.length > 3 && f[3] == "1", hi);
		var right = W - 24;
		if (kind == "s") chevron(hi);
		if (kind == "s") right = W - 52;
		if (kind == "0" || kind == "1") toggle(kind == "1");
		if (kind == "0" || kind == "1") right = W - 80;
		Texts.put(detail, right - 280, 6, 280, f.length > 2 ? f[2] : "", hi ? 0xEDE6FF : Draw.VIOLET);
		follow();
		setVisible(true);
	}

	/** The "No matches" row. */
	public function message(s:String) {
		g.clear();
		fg.clear();
		plain();
		labelTarget = LABEL_X;
		Texts.put(label, LABEL_X, 3, W - 64, s, Draw.DIM);
		detail.visible = false;
		dot.visible = false;
		setVisible(true);
	}

	/** One animation step: the label slides toward where it belongs. Returns whether it moved. */
	public function step():Bool {
		var d = labelTarget - label.x;
		label.x = Math.abs(d) < 0.3 ? labelTarget : label.x + d * 0.35;
		follow();
		return Math.abs(d) >= 0.3;
	}

	function follow() {
		dot.x = label.x + label.textWidth + 16;
	}

	static var CUT = [10.0, 0, 12, 0];

	function plain() {
		Draw.fillBox(g, Draw.box(0, 0, W, H, 10, 0, 12, 0), 0x151D28, 0.86);
		Draw.outline(g, 0, 0, W, H, CUT, 1.5, 0x46546A, 0x46546A, 0.9);
		Draw.fillBox(g, [48.0, 1.5, 178, 1.5, 170, 7, 56, 7], 0x3A4A5E, 0.55);
		Draw.fillBox(g, [W - 122, H - 1.5, W - 30, H - 1.5, W - 36, H - 7, W - 116, H - 7], 0x3A4A5E, 0.55);
		Draw.line(g, [W - 230, H - 6, W - 172, H - 6], 1, 0x4C5C72, 0.8);
		Draw.slashes(g, W - 164, H - 9, 0x4C5C72);
	}

	function mark(on:Bool, hi:Bool) {
		dot.visible = on;
		var d = dot.graphics;
		d.clear();
		d.beginFill(hi ? Draw.CYAN : 0xB06CF0, 1.0);
		d.drawRect(0, H / 2 - 4, 8, 8);
		d.endFill();
	}

	function chevron(hi:Bool) {
		var x = W - 40, y = H / 2;
		Draw.line(fg, [x, y - 8, x + 10, y, x, y + 8], 3.5, hi ? 0x7FEAFF : Draw.VIOLET, 1.0);
	}

	function toggle(on:Bool) {
		var x = W - 70, y = H / 2 - 11;
		if (on) Draw.hgrad(fg, x, y, 46, 22, Draw.CYAN, Draw.MAGENTA, 1, 1) else fg.beginFill(0x283342, 0.95);
		fg.drawRoundRect(x, y, 46, 22, 22, 22);
		fg.endFill();
		fg.beginFill(on ? 0xFFFFFF : 0x8191A6, 1.0);
		fg.drawCircle(on ? x + 35 : x + 11, y + 11, 8);
		fg.endFill();
	}
}

/**
 * The highlight: one neon bar that glides to the highlighted row, with a short glow pulse each time
 * the highlight moves.
 */
class Highlight extends Sprite {
	static inline var W = 792.0;
	static inline var H = 45.0;
	var pulse:Shape;
	var target = 0.0;
	var flash = 0.0;

	public function new() {
		super();
		var s = new Shape();
		addChild(s);
		draw(s.graphics);
		pulse = new Shape();
		addChild(pulse);
		glow(pulse.graphics);
		pulse.alpha = 0;
		visible = false;
	}

	static var CUT = [10.0, 0, 12, 0];

	function draw(g:Graphics) {
		Draw.neon(g, 0, 0, W, H, CUT, 2, Draw.CYAN, Draw.MAGENTA);
		Draw.hgrad(g, 0, 0, W, H, 0x1C6F8C, 0x7A2FA8, 0.82, 0.82);
		Draw.poly(g, Draw.box(2, 2, W - 4, H - 4, 8, 0, 10, 0), 0, 0);
		g.endFill();
		Draw.fillBox(g, [W - 122, H - 2, W - 32, H - 2, W - 38, H - 7, W - 116, H - 7], 0xC08AF0, 0.35);
		Draw.line(g, [W - 230, H - 6, W - 172, H - 6], 1, 0xC9A6F5, 0.5);
		Draw.slashes(g, W - 164, H - 9, 0xC9A6F5);
	}

	/** The pulse: a brighter wash and a wider glow, faded out after each move. */
	function glow(g:Graphics) {
		Draw.outline(g, -7, -7, W + 14, H + 14, CUT, 5, Draw.CYAN, Draw.MAGENTA, 0.18);
		Draw.hgrad(g, 0, 0, W, H, 0x6FEFFF, 0xF08CFF, 0.28, 0.28);
		Draw.poly(g, Draw.box(2, 2, W - 4, H - 4, 8, 0, 10, 0), 0, 0);
		g.endFill();
	}

	/** Moves to row top `y`: glides there, or jumps (`snap`, a new page or the menu opening). */
	public function moveTo(y:Float, snap:Bool) {
		if (snap) this.y = y;
		if (!snap && y != target) flash = 1.0;
		target = y;
		visible = true;
	}

	/** One animation step. Returns whether anything still moves. */
	public function step():Bool {
		var d = target - y;
		y = Math.abs(d) < 0.3 ? target : y + d * 0.4;
		flash = flash < 0.02 ? 0 : flash * 0.82;
		pulse.alpha = flash;
		return Math.abs(d) >= 0.3 || flash > 0;
	}
}

class MenuView extends Sprite {
	/** Where the menu sits on the 1920x1080 stage, and its size there (1.0 = the design size). */
	static inline var X = 40.0;
	static inline var Y = 20.0;
	public static inline var SCALE = 0.93;
	static inline var MAX_ROWS = 10;

	// The design: banner, then title bar, path line, rows, description and footer.
	static inline var L = 12.0;
	static inline var W = 792.0;
	static inline var TITLE_Y = 263.0;
	static inline var TITLE_H = 54.0;
	static inline var PATH_Y = 321.0;
	static inline var PATH_H = 38.0;
	static inline var ROWS_Y = 365.0;
	static inline var ROW_STEP = 50.0;

	var bg:Shape;
	var title:TextField;
	var counter:TextField;
	var path:TextField;
	var searchLabel:TextField;
	var rows:Array<RowView> = [];
	var rowBack:Sprite;
	var rowFront:Sprite;
	var hl:Highlight;
	/** The page shown (its title): a different one slides in. */
	var lastTitle:String = null;
	/** How far the page still has to slide in (1 = all the way, 0 = in place). */
	var slide = 0.0;
	var description:TextField;
	var hints:Array<TextField> = [];

	public function new() {
		super();
		Texts.register();
		banner();
		bg = new Shape();
		addChild(bg);
		title = Texts.make(this, true, 36, Draw.TEXT, TextFormatAlign.LEFT);
		counter = Texts.make(this, false, 30, 0x5AD8F5, TextFormatAlign.RIGHT);
		path = Texts.make(this, false, 24, Draw.DIM, TextFormatAlign.LEFT);
		searchLabel = Texts.make(this, false, 24, Draw.CYAN, TextFormatAlign.LEFT);
		makeRows();
		description = Texts.make(this, false, 26, 0xEEF1F8, TextFormatAlign.LEFT);
		description.wordWrap = true;
		description.multiline = true;
		makeHints();
		scaleX = scaleY = SCALE;
		x = X;
		y = Y;
		visible = false;
		addEventListener(Event.ENTER_FRAME, onFrame);
	}

	function banner() {
		var b = new Bitmap(new BannerData(0, 0));
		b.smoothing = true;
		b.alpha = 0.92;
		addChild(b);
	}

	function makeRows() {
		rowBack = new Sprite();
		addChild(rowBack);
		hl = new Highlight();
		hl.x = L;
		addChild(hl);
		rowFront = new Sprite();
		addChild(rowFront);
		for (i in 0...MAX_ROWS) {
			var r = new RowView(rowBack, rowFront);
			r.place(L, ROWS_Y + i * ROW_STEP);
			rows.push(r);
		}
	}

	/** Every frame: the highlight glides, labels slide, a new page slides in. */
	function onFrame(_:Event) {
		if (!visible) return;
		hl.step();
		for (r in rows) r.step();
		slide = slide < 0.02 ? 0 : slide * 0.7;
		pageOffset();
	}

	function pageOffset() {
		var dx = 28 * slide;
		rowBack.x = rowFront.x = dx;
		hl.x = L + dx;
		rowBack.alpha = rowFront.alpha = hl.alpha = 1 - slide;
	}

	/** Puts the highlight on row `highlighted` (-1: none); `snap` jumps instead of gliding. */
	function highlightRow(highlighted:Int, count:Int, snap:Bool) {
		hl.visible = highlighted >= 0 && highlighted < count;
		if (hl.visible) hl.moveTo(ROWS_Y + highlighted * ROW_STEP, snap);
	}

	function makeHints() {
		for (i in 0...6) {
			var t = Texts.make(this, false, 24, 0xDFE4EE, TextFormatAlign.CENTER);
			hints.push(t);
		}
	}

	/**
	 * Shows the menu.
	 * - `rows`: one row per line; each line is `kind \t label \t detail \t mark`, kind being `a`
	 *   (action), `s` (submenu), `0` / `1` (toggle off / on), mark `1` for a marked row.
	 * - `highlighted`: index into `rows`, or -1.
	 * - `counterText`: "position / count".
	 * - `search`: the search text, or null for a page without a search field.
	 * - `pathText`: "HOME > PLAYER", shown when the page has no search field.
	 * - `hintsText`: the footer, lines of tab-separated hints.
	 */
	@:keep public function viper_set(titleText:String, search:String, counterText:String, rowsText:String, highlighted:Int,
			descriptionText:String, ?searchText:String, ?noMatches:String, ?pathText:String, ?hintsText:String):Bool {
		bg.graphics.clear();
		titleBar(titleText, counterText);
		pathLine(search, searchText, pathText);
		var lines = rowsText == null || rowsText == "" ? [] : rowsText.split("\n");
		var newPage = !visible || titleText != lastTitle;
		if (newPage && visible) slide = 1.0;
		lastTitle = titleText;
		showRows(lines, highlighted, newPage);
		highlightRow(highlighted, lines.length, newPage);
		pageOffset();
		if (lines.length == 0) rows[0].message(noMatches == null ? "No matches" : noMatches);
		var shown = lines.length == 0 ? 1 : lines.length;
		scrollbar(counterText, highlighted, shown);
		var y = ROWS_Y + shown * ROW_STEP + 6;
		y = descriptionBox(y, descriptionText);
		footer(y, hintsText);
		visible = true;
		return true;
	}

	@:keep public function viper_hide():Bool {
		visible = false;
		return true;
	}

	function titleBar(titleText:String, counterText:String) {
		var g = bg.graphics;
		Draw.hgrad(g, L, TITLE_Y, W, TITLE_H, 0x1C3246, 0x3A1E50, 0.88, 0.88);
		g.drawRect(L, TITLE_Y, W, TITLE_H);
		g.endFill();
		Texts.put(title, L + 32, TITLE_Y + 4, W - 220, titleText, Draw.TEXT);
		Texts.put(counter, L + W - 200, TITLE_Y + 8, 176, counterText, 0x5AD8F5);
	}

	function pathLine(search:String, searchText:String, pathText:String) {
		var g = bg.graphics;
		g.beginFill(0x1B2735, 0.85);
		g.drawRect(L, PATH_Y, W, PATH_H);
		g.endFill();
		var label = searchText == null ? "Search:" : searchText;
		if (search == null) Texts.put(path, L + 32, PATH_Y + 3, W - 64, pathText == null ? "" : pathText, Draw.DIM);
		searchLabel.visible = search != null;
		if (search != null) searchField(label, search);
	}

	function searchField(label:String, search:String) {
		Texts.put(searchLabel, L + 32, PATH_Y + 3, 300, label, Draw.CYAN);
		var lx = L + 32 + searchLabel.textWidth + 10;
		Texts.put(path, lx, PATH_Y + 3, L + W - 32 - lx, search + "_", Draw.TEXT);
	}

	function showRows(lines:Array<String>, highlighted:Int, snap:Bool) {
		for (i in 0...MAX_ROWS) {
			rows[i].setVisible(false);
			if (i < lines.length) rows[i].show(lines[i].split("\t"), i == highlighted, snap);
		}
	}

	/** A thin bar right of the rows when the page has more rows than fit. */
	function scrollbar(counterText:String, highlighted:Int, shown:Int) {
		var parts = counterText == null ? [] : counterText.split("/");
		var count = parts.length > 1 ? Std.parseInt(StringTools.trim(parts[1])) : 0;
		if (count == null || count <= MAX_ROWS) return;
		var position = Std.parseInt(StringTools.trim(parts[0]));
		var top = position - 1 - (highlighted < 0 ? 0 : highlighted);
		var track = shown * ROW_STEP - 5;
		var thumb = Math.max(24, track * MAX_ROWS / count);
		var g = bg.graphics;
		g.beginFill(0x2A3646, 0.7);
		g.drawRect(L + W + 5, ROWS_Y, 3, track);
		g.endFill();
		Draw.hgrad(g, L + W + 4, 0, 5, 1, Draw.CYAN, Draw.MAGENTA, 1, 1);
		g.drawRect(L + W + 4, ROWS_Y + (track - thumb) * top / (count - MAX_ROWS), 5, thumb);
		g.endFill();
	}

	/** The highlighted row's description; returns where the footer starts. */
	function descriptionBox(y:Float, text:String):Float {
		description.visible = text != null && text != "";
		if (!description.visible) return y;
		Texts.put(description, L + 28, y + 12, W - 56, text, 0xEEF1F8);
		description.autoSize = TextFieldAutoSize.LEFT;
		var h = description.height + 22;
		var g = bg.graphics;
		Draw.hgrad(g, L, y, W, h, 0x13263A, 0x2C1844, 0.9, 0.9);
		Draw.poly(g, Draw.box(L, y, W, h, 14, 14, 14, 14), 0, 0);
		g.endFill();
		Draw.outline(g, L, y, W, h, [14.0, 14, 14, 14], 1.5, 0x5FA8E8, 0xB070E8, 0.8);
		brackets(y, h);
		return y + h;
	}

	/** The neon corner pieces of the description box: cyan on the left, magenta on the right. */
	function brackets(y:Float, h:Float) {
		var g = bg.graphics, r = L + W;
		for (a in [0.15, 1.0]) {
			var t = a < 1 ? 8.0 : 3.0;
			Draw.line(g, [L + 70, y, L + 14, y, L, y + 14, L, y + h - 14, L + 14, y + h, L + 70, y + h], t, Draw.CYAN, a);
			Draw.line(g, [r - 70, y, r - 14, y, r, y + 14, r, y + h - 14, r - 14, y + h, r - 70, y + h], t, Draw.MAGENTA, a);
		}
	}

	/** Key hints under the menu: lines of tab-separated hints, each line spread evenly. */
	function footer(y:Float, text:String) {
		var lines = text == null || text == "" ? [] : text.split("\n");
		for (t in hints) t.visible = false;
		if (lines.length == 0) return;
		var h = lines.length * 38 + 10;
		var g = bg.graphics;
		Draw.fillBox(g, Draw.box(L + 4, y, W - 8, h, 0, 0, 12, 12), 0x121A25, 0.88);
		Draw.outline(g, L + 4, y, W - 8, h, [0.0, 0, 12, 12], 1.2, 0x3A4658, 0x3A4658, 0.9);
		var n = 0;
		for (i in 0...lines.length) n = hintLine(lines[i].split("\t"), y + 4 + i * 38, n);
	}

	function hintLine(items:Array<String>, y:Float, n:Int):Int {
		var col = W / items.length;
		for (j in 0...items.length) {
			if (n < hints.length) Texts.put(hints[n], L + j * col, y + 4, col, items[j], 0xDFE4EE);
			n++;
		}
		return n;
	}
}

/**
 * Images a mod shows on screen (game textures, by `img://<dictionary key>/<texture hash>`), on a
 * layer under the menu. VIper calls `root.viper_images(spec)` with the whole set whenever it
 * changes: one image per line, `url \t x \t y \t width \t height` in stage pixels (1920x1080).
 */
class ImageLayer extends Sprite {
	var shown:Map<String, Loader> = new Map();

	public function new() {
		super();
	}

	@:keep public function viper_images(spec:String):Bool {
		var keep = new Map<String, Bool>();
		var lines = spec == null || spec == "" ? [] : spec.split("\n");
		for (line in lines) {
			var f = line.split("\t");
			if (f.length < 5) continue;
			var key = line;
			keep.set(key, true);
			if (shown.exists(key)) continue;
			var l = new Loader();
			l.x = Std.parseFloat(f[1]);
			l.y = Std.parseFloat(f[2]);
			var w = Std.parseFloat(f[3]), h = Std.parseFloat(f[4]);
			l.contentLoaderInfo.addEventListener(Event.COMPLETE, function(_) {
				l.width = w;
				l.height = h;
			});
			l.load(new URLRequest(f[0]));
			addChild(l);
			shown.set(key, l);
		}
		for (key in [for (k in shown.keys()) k]) {
			if (!keep.exists(key)) {
				var l = shown.get(key);
				removeChild(l);
				l.unload();
				shown.remove(key);
			}
		}
		return true;
	}
}

#if viper_preview_anim
/** Preview only: moves the highlight down the main page, opens Player, comes back. */
class PreviewAnim {
	static var frame = 0;
	static var m:MenuView;
	static var DESC = ["God mode, health and abilities, the wanted level and heat, movement (noclip, run speed, super jump), your clothes, becoming anyone, animations, first person, cash, Jason and Lucia.", "Weapons: give, remove, ammo and attachments.", "Spawn, repair and tune vehicles.", "Teleport to a waypoint or a saved place."];

	public static function start(view:MenuView) {
		m = view;
		mainPage(0);
		flash.Lib.current.addEventListener(Event.ENTER_FRAME, tick);
	}

	static function mainPage(i:Int) {
		m.viper_set("MAIN MENU", null, (i + 1) + " / 11", ROWS, i, DESC[i % 4], "Search:", "No matches", "HOME",
			"Up/Down: Navigate\tPgUp/PgDn: Page\nEnter: Select\tEsc: Back\tF7: Close");
	}

	static function player(i:Int) {
		m.viper_set("PLAYER", null, (i + 1) + " / 11", "1\tGod Mode\t\t0\na\tHeal & Restore Vitals\t\t0\ns\tWanted Level\t0 stars\t1\ns\tMovement\t\t1\ns\tWardrobe\t\t0\n0\tFirst Person\t\t0", i,
			"Invincible and immune to damage.", "Search:", "No matches", "HOME > PLAYER",
			"Up/Down: Navigate\tPgUp/PgDn: Page\nEnter: Select\tEsc: Back\tF7: Close");
	}

	static var ROWS = "s\tPlayer\t\t1\ns\tWeapons\t\t0\ns\tVehicle\t\t1\ns\tTeleport\t\t0\ns\tSpawner\t\t0\ns\tWorld\t\t0\ns\tNPC Inspector\t\t0\ns\tVisuals\t\t0\ns\tCreator & Freecam\t\t0\ns\tMission\t\t0";
	static var SCRIPT = [0, 1, 2, 3, 2, 1, 0, -1, 10, 11, 12, 13, 12, 11, -2];

	static function tick(_:Event) {
		frame++;
		if (frame % 18 != 0) return;
		var k = SCRIPT[Std.int(frame / 18) % SCRIPT.length];
		if (k >= 10) player(k - 10) else if (k == -1) player(0) else if (k == -2) mainPage(0) else mainPage(k);
	}
}
#end

/** Entry point: the movie's root is Haxe's boot clip, so the menu is added to it. */
class Menu {
	static function main() {
		// The movie's root is Haxe's boot clip: put the menu on it and publish the entry points
		// there, as `root.viper_set` / `root.viper_hide` (fields MenuBuild adds to it).
		var m = new MenuView();
		var images = new ImageLayer();
		var root:Dynamic = flash.Lib.current;
		root.addChild(images);
		root.addChild(m);
		root.viper_images = images.viper_images;
		root.viper_set = m.viper_set;
		root.viper_hide = m.viper_hide;
		#if viper_preview_images
		images.viper_images("https://example.org/x.png\t100\t100\t256\t256");
		#end
		#if viper_preview_anim
		PreviewAnim.start(m);
		#elseif viper_preview_main
		m.viper_set("MAIN MENU", null, "1 / 11",
			"s\tPlayer\t\t1\ns\tWeapons\t\t0\ns\tVehicle\t\t1\ns\tTeleport\t\t0\ns\tSpawner\t\t0\ns\tWorld\t\t0\ns\tNPC Inspector\t\t0\ns\tVisuals\t\t0\ns\tCreator & Freecam\t\t0\ns\tMission\t\t0",
			0, "God mode, health and abilities, the wanted level and heat, movement (noclip, run speed, super jump), your clothes, becoming anyone, animations, first person, cash, Jason and Lucia.",
			"Search:", "No matches", "HOME", "Up/Down: Navigate\tPgUp/PgDn: Page\nEnter: Select\tEsc: Back\tF7: Close");
		#elseif viper_preview_spawn
		m.viper_set("VEHICLE SPAWNER", "ban", "2 / 24",
			"1\tSpawn Inside\t\t0\n0\tNo Trackers\t\t0\na\tBanshee\tBravado\t0\na\tBanshee 900R\tBravado\t0\ns\tPlacement\tBeside You\t0\na\tBandito\tBF\t0", 2, "",
			"Search:", "No matches", "HOME > SPAWNER > VEHICLE SPAWNER", "D-Pad: Navigate\tLB/RB: Page\nA: Select\tB: Back");
		#end
	}
}
