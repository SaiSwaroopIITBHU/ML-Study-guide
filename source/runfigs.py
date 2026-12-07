"""python3 runfigs.py [name ...]  -> rebuild the named figures (or all)"""
import os, sys, glob, importlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figkit
for m in sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "figscripts", "f*.py"))):
    importlib.import_module("figscripts." + os.path.basename(m)[:-3])
names = sys.argv[1:] or list(figkit.REGISTRY)
for n in names:
    try:
        figkit.REGISTRY[n]()
    except Exception as e:
        print("FAIL", n, repr(e)[:200]); figkit.plt.close("all")
print("built", len(names))
