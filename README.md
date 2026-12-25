# CP77 DAZ Bridge

Blender add-on that brings DAZ Studio clothing to Cyberpunk 2077.

- Turns a V body (vanilla, Hyst Angel or another body mod) into morph sliders for Genesis
- Sends dressed Genesis figures from DAZ Studio to Blender, already fitted and weighted
- Weight painting, pose tests and cloth bones for skirts and dresses
- Exports `.glb` files for WolvenKit with GarmentSupport and textures
- Builds and installs a complete ArchiveXL item mod through WolvenKit.CLI
- Finds the other colours of a DAZ product, recolours fabric and exports every colour as an item
- Makes inventory icons and a Virtual Atelier store
- Renders a poster and packs a ZIP for Nexus Mods
- Opens its WolvenKit projects again, also when the `.blend` file was never saved

Works with Blender 4.2 or newer and DAZ Studio 4 and 6. Made for Genesis 8 Female; V's head is only added on that figure.

## Install

1. Download [`cp77_daz_bridge.py`](cp77_daz_bridge.py).
2. In Blender, open **Edit > Preferences > Add-ons**, choose **Install from Disk** and pick the file.
3. In the 3D Viewport, press **N** and open the **CP77 DAZ** tab.

Later versions can be installed with the update button in that tab.

## Use

The panel has three tabs and a gear: **Clothes**, **Fit**, **Mod** and **Setup**.

1. **Setup:** click **Create morph from body .glb** and pick the body, both arms and optionally the head, exported with WolvenKit. Restart DAZ Studio. Two sliders appear in **Parameters > Actor > CP77**: **CP77 _body_** for body and head with flat feet, and **CP77 _body_ Heels** to raise the heels.
2. **Clothes:** dress Genesis in DAZ Studio, then run **Scripts > CP77 > CP77 Send _body_**. Blender opens with the clothing. Bows, buttons and buckles are joined to the garment they hang on. Sending switches DAZ Studio to base resolution while it reads the meshes and puts it back afterwards; Blender keeps the body ready between garments and keeps an index of the presets in your DAZ library, so later sends are much faster (the report shows the time per garment). Click a garment in the list to change its name, slot and colours; the rest is under **More**, such as **Split off selected part** to turn a one-piece garment into a top and a bottom.
   - **CP77 Toolkit _body_** (Scripts > CP77) is the bigger window for DAZ Studio: it lists everything Genesis wears with notes (missing textures, hidden, dense meshes that Blender simplifies, dForce, SubD), lets you tick what to send and whether Blender opens or exports right away, fits clothing that is not fitted to Genesis yet, shows V's shape on Genesis, zeroes the pose, opens the dForce Helper, the jobs folder and the last report. It checks GitHub once a day; **Update now** lets Blender install the new add-on in the background and write new DAZ scripts. The DAZ scripts are also renewed by themselves whenever the add-on was updated.
   - **dForce (optional):** before sending, run **Scripts > CP77 > CP77 dForce Helper**. It looks at every part and suggests what moves (Cloth), what keeps its shape (Stiff: bands, straps, collars) and what stays still (Pinned: buttons, buckles, soles, linings, tiny or solid parts), plus a fabric from the names; shoes and jewelry are left out. **Use suggestions** takes them all, or set parts by hand. To move only part of one mesh, pick a body area (Breasts, Glutes, Front, Back, Shoulders and straps, Hanging parts) and press **Move only this**: on a bra, Breasts lets the cups move while the back band and straps follow the body. **Keep this still** does the opposite and **Show** selects the area so you can adjust it. **Pin selection** pins polygons selected with the Geometry Editor, and **Pin top edge** holds up waistbands and tube tops. **Frames** can be the current frame, your own timeline, or a transition it keys on the timeline from the zero pose (and base shape) to your pose. For speed, only the body collides during the run and it uses the base-resolution body; the log shows the time and warns when the CPU simulates instead of the graphics card. **Apply + Simulate** checks the result for blowups and tries again with safer settings. Send the clothing afterwards from the last frame; with **Auto fit** off Blender keeps the simulated shape.
3. **Fit:** edit the shape, test poses and paint weights.
4. **Mod:** type a mod name and author. The prefix is put before the mod, item and store names (`ryb VP` in the game, `ryb_VP` in file names and item IDs); change it to your own. Each garment has its own name, file name and slot; the list has every [Equipment-EX](https://github.com/psiberx/cp2077-equipment-ex) slot. Then click one of these:

   - **Export .archive** makes the `.mesh`, `.xbm` and ArchiveXL item files and packs them. The result is in the `packed` folder of the project.
   - **Export and install** also copies the mod to the game.

   Textures come from the Principled BSDF of each material. Pictures are used as they are; anything else, such as noise, mixes, mapping or bump, is baked to a texture first.

   **Icons and store:** every garment gets an inventory icon, rendered by Blender or from your own picture. The mod also gets a store for [Virtual Atelier](https://www.nexusmods.com/cyberpunk2077/mods/2987) with a name, an icon and prices. Save a store with **+** to choose it in other mods; mods with the same store name share one store. A store is made once and then reused. **Make only the store** adds or updates it without making the clothing again. **Store as its own mod** makes the store alone (its script and icon, no clothing) as a separate ZIP, to put on Nexus as the shop of all your mods. Then pick that store with **Choose a store you already have** (the list also finds the stores made by this add-on in your other projects and in the game folder, even ones you never saved), or choose **Store: Already made** yourself, in your clothing mods: they only add their items to that store and do not carry its files again (a store saved from its own mod is chosen this way by itself), and their Nexus page lists the store's mod as a requirement (**Store mod link**). Without Virtual Atelier the game ignores that file.

   **Colours:** the material presets of the product in your DAZ library become a list of colours. Click one to see it on the garment, untick the ones you do not want, or press **+** to make your own with a colour picker. Every ticked colour becomes an item with its own icon. Under the garment list, the **colour set** picker (with ◀ ▶) shows one colour on every garment at once, and the eye buttons hide or show a garment, one of its meshes, V's body, or everything but the chosen garment (**Solo**). Colours are paired across the parts of one product (the same name or number, one outfit preset, or the colours worn in DAZ); a colour that the other parts do not have is left out (unticked, marked with a broken link) and the panel shows which garments share the selected colour. With **Catchy colour names** (Mod > Options) colours are called things like _Cherry Bomb_ instead of _Red_, two-colour presets get one name for the pair (_Tuxedo_ for black and white, _Candy Cane_ for red and white, _Black Mamba_ for black and green), matching colours share one name, and **More > New catchy names** gives other ones; the item IDs keep the DAZ names. Ticking or renaming a colour does the same on its partners.

   **See-through** keeps lace, net and other thin fabric see-through. **Soft** fades the fabric as its opacity texture says, **Cutout** is sharp, for lace with a clear pattern, and **Film** is a smooth layer, as latex or wet fabric. Switch it off for solid fabric. **Feet** turns shoes to V's high heels or flat feet and adds the ArchiveXL tags; the angle is measured from the game when possible.

   **Layers:** under see-through fabric, clothing is not pressed against the skin. Change this with **Clothes > More > Below**. When another garment is worn over it, cloth lying on the skin is pressed onto it while loose parts stay where they are, and hard garments (bones, horns, armour, metal: found from closed carved pieces and from the names) keep their exact shape, so they never stretch under the breasts or over the hips. Change this with **Clothes > More > Under clothing** (Automatic, Pressed flat, Keep shape). Hard garments are also fitted differently: when most of a garment is closed pieces that are thick and round (bones, horns; thick leather with its back side modelled is flat and stays cloth), every piece follows V's body smoothly and keeps its edge lengths, even one that reaches around the body, and it is lifted out of the skin as a whole instead of point by point; it does not span the hollows between the breasts like fabric.

   **Open project** opens the `.cpmodproj` of an earlier mod. It uses the last safety copy, which is saved every two minutes and when Blender closes. If there is none, the clothing is rebuilt from the project's meshes and textures.

   To build the mod in WolvenKit yourself, use **Export .glb only**.

   This step needs `WolvenKit.CLI.exe` (a separate download named WolvenKit.Console) and the game. In the game you need RED4ext, TweakXL, ArchiveXL and Cyber Engine Tweaks. Without Equipment-EX the items use the normal clothing slots.

   The file formats follow WolvenKit's source code. Clothing made this way has been worn in the game; the icons, the colours and the store work there too. The soft look and the feet have not been tested there yet. Items are for female V.

   **Moving cloth with JADE:** download the "FOR MODDERS" packages of [JADE Cloth Physics](https://www.nexusmods.com/cyberpunk2077/mods/9131) (Long Skirt, Short Skirt, ...) from Nexus Mods, unpack them into one folder and choose it under Setup > Folders > **JADE**. Their files go into your mods, never into this add-on, as JADE's permissions ask. Then pick a module under **Cloth physics** for a skirt or dress and click **Apply** (an export does it too). The JADE meshes are turned onto V's skeleton; the skirt part of the garment takes their weights (also a hem below the JADE skirt), while the waist, the top and anything on the arms keep following the body bones that a JADE mesh carries (other body bones give their weight to the nearest of these). Under **Stays on the body**, tick the materials that must keep following the legs and hips instead of the cloth, such as garters, belts and leg straps; the usual names are ticked the first time. The export makes the .mesh on top of JADE's own .mesh, so it has its bones, and adds JADE's entAnimatedComponent (its rig and animgraph from the JADE mod) to the _mesh.ent. A long skirt has more bones than one mesh can hold, so, like JADE's own example, it becomes two meshes (`_jade2_` is the lower half); along the cut both halves use only the bones they share, so they do not come apart. Players need the JADE mod of the same module; the Nexus page lists it. JADE's rig is made for the vanilla body, so on bigger bodies the legs may touch the skirt more. Not tested in the game yet.

5. **Mod > Share:** **Poster** renders a picture with all colours. **ZIP for Nexus** packs the last export and writes a draft of the description with the requirements. **Make page (BBCode)** under Nexus page writes the whole description for Nexus Mods: a logo with the mod name (logo.png, see-through background, in a colour taken from the clothing), the features it finds in the export (items, colours, body, store, Equipment-EX slots, see-through fabric, heels), every item with its colours as coloured swatches, requirements, installation, console commands and files in spoilers, and credits. It is copied to the clipboard and saved as nexus_description.txt with a short summary for the Brief overview (nexus_summary.txt); nexus_preview.html shows how it will look. Upload logo.png and poster.png to the Images tab of your mod, paste their links under Nexus page and click again, so the pictures appear in the description. **More features** and **Credits** take your own lines, separated by ;. The **Check** panel lists what to fix before exporting. Icons, posters and large texture bakes render on the graphics card when there is one (OptiX on NVIDIA RTX, else CUDA, HIP, Metal or oneAPI; Setup > Speed > **Use the graphics card**), all colours of a garment share one icon scene, and WolvenKit converts textures in the background while Blender goes on. A small compiled engine (C source in `engine/`, carried inside the add-on) finds the closest points on the skin and smooths along the mesh on every processor core; without it Blender's own tools give the same result, slower. When Blender is already open, DAZ Studio hands the clothing straight to it (Setup > Speed > **Take clothing in this Blender**): no new Blender starts, and the body, its test poses and the engine trees are already loaded. The prepared body (its weights, surface and test poses) is also kept on disk next to the settings, so a newly started Blender does not read it again. During a build, WolvenKit works on each garment's .mesh and item files on its own thread (two garments at a time) while Blender goes on with the next garment; if Blender ever crashes during an export, turn off Setup > Speed > **WolvenKit in the background** to run the steps one after the other. WolvenKit reads the game's template files once and the add-on keeps them. Every import and export is timed: the report shows the time per step, and Setup > Speed shows the averages (kept in timings.json next to the settings).

Folders and settings are saved outside the add-on, so updates and new files do not reset them.

## Before you share a mod

DAZ content in a game needs an [Interactive License](https://www.daz3d.com/interactive-license-info). Ask the authors of body mods before you include their files.

## Credits

Made by **ryourbee** · [Instagram](https://instagram.com/rayandiakhmad)

The poster title uses [Cormorant Garamond](https://github.com/CatharsisFonts/Cormorant) by The Cormorant Project Authors, under the SIL Open Font License 1.1.
