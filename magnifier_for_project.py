import ctypes
import tkinter as tk
import mss
from PIL import Image, ImageTk



try:
    ctypes.windll.shcore.SetProcessDpiAwareness(1)
except Exception:
    ctypes.windll.user32.SetProcessDPIAware()


class MagnifierWidget:

    def __init__(self, x=500, y=300, width=400, height=250, zoom=2.5):
        # Exposed position and dimension attributes
        self.x = int(x)
        self.y = int(y)
        self.width = width
        self.height = height
        self.zoom = zoom
        self.is_visible = True
        

        self.root = tk.Tk()
        self.root.overrideredirect(True)
        self.root.wm_attributes("-topmost", True)
        self.root.geometry(f"{self.width}x{self.height}+{self.x}+{self.y}")

        self.canvas = tk.Label(self.root, bd=2, relief="solid", bg="black")
        self.canvas.pack(fill="both", expand=True)

        self.sct = mss.mss()
        self._apply_capture_exclusion()

    def _apply_capture_exclusion(self):
        self.root.update_idletasks()
        hwnd = ctypes.windll.user32.GetParent(self.root.winfo_id())
        WDA_EXCLUDEFROMCAPTURE = 0x00000011
        ctypes.windll.user32.SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE)

    def update(self, changeinx=0, changeiny=0):
        """Updates stored x/y using deltas (or uses reassigned self.x/self.y) and renders 1 frame."""
        # Update stored coordinates
        self.x = int(self.x + changeinx)
        self.y = int(self.y + changeiny)
        screen_w = self.root.winfo_screenwidth()
        screen_h = self.root.winfo_screenheight()

        if self.x < 0: self.x = 0
        if self.x + self.width > screen_w: self.x = screen_w - self.width
        if self.y < 0: self.y = 0
        if self.y + self.height > screen_h: self.y = screen_h - self.height


        self.root.geometry(f"{self.width}x{self.height}+{self.x}+{self.y}")

        # Calculate smaller centered capture box
        crop_w = int(self.width / self.zoom)
        crop_h = int(self.height / self.zoom)
        crop_left = self.x + (self.width - crop_w) // 2
        crop_top = self.y + (self.height - crop_h) // 2

        # Clamp capture region inside screen bounds so it never crashes at edges
        bounds = self.sct.monitors[0]
        min_x, min_y = bounds["left"], bounds["top"]
        max_x = min_x + bounds["width"] - crop_w
        max_y = min_y + bounds["height"] - crop_h

        crop_left = max(min_x, min(crop_left, max_x))
        crop_top = max(min_y, min(crop_top, max_y))

        monitor_region = {
            "top": crop_top,
            "left": crop_left,
            "width": crop_w,
            "height": crop_h,
        }

        sct_img = self.sct.grab(monitor_region)
        img = Image.frombytes("RGB", sct_img.size, sct_img.bgra, "raw", "BGRX")
        zoomed = img.resize((self.width, self.height), Image.Resampling.BILINEAR)

        photo = ImageTk.PhotoImage(zoomed)
        self.canvas.config(image=photo)
        self.canvas.image = photo

        self.root.update_idletasks()
        self.root.update()

    def close(self):
        self.root.destroy()

    def hide(self):
        """Hides the magnifier window without destroying it."""
        if self.is_visible:
            self.root.withdraw()
            self.is_visible = False

    def reopen(self):
        """Shows a previously hidden magnifier window."""
        if not self.is_visible:
            self.root.deiconify()
            self.root.wm_attributes("-topmost", True)
            self.root.geometry(f"{self.width}x{self.height}+{round(self.x)}+{round(self.y)}")
            self._apply_capture_exclusion()
            self.is_visible = True
