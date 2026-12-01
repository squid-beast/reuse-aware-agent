# Worked examples

The tasks where `embeddings-v1`'s reuse recall differs from `baseline-v1`'s. `make report` writes everything between the markers from `data/tasks.json`, `data/task_notes.json`, `data/blocks/embeddings.json`, `results/` and the committed `runs/*/preds.json` and `manifest.json`, so no number here is typed by hand. The human patch is not in the repo (the SWE-bench Verified rows are not redistributed), so each task links the upstream pull request that fixed it.

How to read them, from the patches below. Reuse recall reads calls statically from the lines a patch adds and matches them by name (README, Limits), and three of the four differences come from that reading, not from the list:

- **django__django-16950.** Both runs patched the same check in `BaseInlineFormSet.add_fields`, on a line that calls the golden `has_default()`. The run with the list rewrote that line, so the call sits on an added line and counts; the baseline left it as it was, so its call is context and does not count. The list did not hold the golden function.
- **django__django-15569.** The list held the golden `_clear_cached_lookups`, and the baseline called it. The run with the list ended in `RepeatedFormatError` before it wrote any patch.
- **pydata__xarray-7229.** The list did not hold the golden `apply_ufunc`. The baseline added a new call to it; the run with the list changed the arguments of the existing call but not the line that names it, so its call does not count. Its new call to `duck_array_ops.where` matches the three listed methods named `where` by name only.
- **django__django-16333.** The alias case. The human patch calls `self.save_m2m()`, which a model form binds to its method `_save_m2m`; the run with the list called `self._save_m2m()`, the same method under the name the list showed, and name-only matching counts it as a miss.

Each run line also gives scope recall (E14, [analysis](analysis.md#e14-scope-recall-exploratory)), which reads calls anywhere in the functions a patch edits and resolves such aliases.

<!-- examples:start -->

### [django__django-16950](https://github.com/django/django/pull/16950)

Django admin: saving a model with inline forms ignores a UUIDField's default value.

Golden set: `has_default`. The list `embeddings-v1` saw:

1. `ModelAdminChecks._check_inlines(self, obj)`
2. `InlineAdminForm.needs_explicit_pk_field(self)`
3. `ModelAdminChecks._check_inlines_item(self, obj, inline, label)`
4. `InlineModelAdmin.get_queryset(self, request)`
5. `InlineModelAdminChecks._check_extra(self, obj)`

`baseline-v1`: resolved, reuse recall 0.00, scope recall 1.00, exit status Submitted; listed functions its patch calls: none.

````diff
diff --git a/django/forms/models.py b/django/forms/models.py
index 3fa04b821f..7f1c9506eb 100644
--- a/django/forms/models.py
+++ b/django/forms/models.py
@@ -1172,15 +1172,24 @@ class BaseInlineFormSet(BaseModelFormSet):
 
         # If we're adding a new object, ignore a parent's auto-generated key
         # as it will be regenerated on the save request.
+        ignore_default = False
         if self.instance._state.adding:
             if kwargs.get("to_field") is not None:
                 to_field = self.instance._meta.get_field(kwargs["to_field"])
             else:
                 to_field = self.instance._meta.pk
             if to_field.has_default():
-                setattr(self.instance, to_field.attname, None)
+                if to_field.primary_key:
+                    # The primary key is regenerated on save().
+                    setattr(self.instance, to_field.attname, None)
+                else:
+                    # A non-pk to_field is not regenerated on save(), so keep
+                    # the parent's value and only hide it in the form.
+                    ignore_default = True
 
         form.fields[name] = InlineForeignKeyField(self.instance, **kwargs)
+        if ignore_default:
+            form.fields[name].initial = None
 
     def get_unique_error_message(self, unique_check):
         unique_check = [field for field in unique_check if field != self.fk.name]
````

`embeddings-v1`: resolved, reuse recall 1.00, scope recall 1.00, exit status Submitted; listed functions its patch calls: none.

````diff
diff --git a/django/forms/models.py b/django/forms/models.py
index 3fa04b821f..6f614f9355 100644
--- a/django/forms/models.py
+++ b/django/forms/models.py
@@ -1177,7 +1177,9 @@ class BaseInlineFormSet(BaseModelFormSet):
                 to_field = self.instance._meta.get_field(kwargs["to_field"])
             else:
                 to_field = self.instance._meta.pk
-            if to_field.has_default():
+            # Only the primary key is regenerated on save; a non-pk field
+            # referenced via to_field must keep its value.
+            if to_field.primary_key and to_field.has_default():
                 setattr(self.instance, to_field.attname, None)
 
         form.fields[name] = InlineForeignKeyField(self.instance, **kwargs)
````

### [django__django-15569](https://github.com/django/django/pull/15569)

Django ORM: unregistering a lookup does not clear the lookup cache, so the removed lookup still works.

Golden set: `_clear_cached_lookups`. The list `embeddings-v1` saw:

1. `RegisterLookupMixin._unregister_lookup(cls, lookup, lookup_name=None)`
2. `RegisterLookupMixin._clear_cached_lookups(cls)` (golden)
3. `RegisterLookupMixin.register_lookup(cls, lookup, lookup_name=None)`
4. `RegisterLookupMixin.get_lookup(self, lookup_name)`
5. `RegisterLookupMixin._get_lookup(cls, lookup_name)`

`baseline-v1`: resolved, reuse recall 1.00, scope recall 1.00, exit status Submitted; listed functions its patch calls: `RegisterLookupMixin._clear_cached_lookups`.

````diff
diff --git a/django/db/models/query_utils.py b/django/db/models/query_utils.py
index 0caa165e15..6917820604 100644
--- a/django/db/models/query_utils.py
+++ b/django/db/models/query_utils.py
@@ -217,6 +217,7 @@ class RegisterLookupMixin:
         if lookup_name is None:
             lookup_name = lookup.lookup_name
         del cls.class_lookups[lookup_name]
+        cls._clear_cached_lookups()
 
 
 def select_related_descend(field, restricted, requested, load_fields, reverse=False):
````

`embeddings-v1`: no patch, reuse recall 0.00, scope recall 0.00, exit status RepeatedFormatError; listed functions its patch calls: none.

No patch.

### [pydata__xarray-7229](https://github.com/pydata/xarray/pull/7229)

xarray: xr.where with keep_attrs=True overwrites the coordinates' attributes with the variable's attributes.

Golden set: `apply_ufunc`. The list `embeddings-v1` saw:

1. `where(cond, x, y, keep_attrs=None)`
2. `DataWithCoords.where(self: T_DataWithCoords, cond: Any, other: Any=dtypes.NA, drop: bool=False) -> T_DataWithCoords`
3. `Dataset.filter_by_attrs(self: T_Dataset, **kwargs) -> T_Dataset`
4. `GroupBy.where(self, cond, other=dtypes.NA) -> T_Xarray`
5. `DataWithCoords.assign_attrs(self: T_DataWithCoords, *args: Any, **kwargs: Any) -> T_DataWithCoords`

`baseline-v1`: unresolved, reuse recall 1.00, scope recall 1.00, exit status Submitted; listed functions its patch calls: none.

````diff
diff --git a/xarray/core/computation.py b/xarray/core/computation.py
index 3f7e8f74..7bbb4f23 100644
--- a/xarray/core/computation.py
+++ b/xarray/core/computation.py
@@ -1858,9 +1858,24 @@ def where(cond, x, y, keep_attrs=None):
     if keep_attrs is None:
         keep_attrs = _get_keep_attrs(default=False)
     if keep_attrs is True:
-        # keep the attributes of x, the second parameter, by default to
-        # be consistent with the `where` method of `DataArray` and `Dataset`
-        keep_attrs = lambda attrs, context: getattr(x, "attrs", {})
+        # Keep the attributes of x, the second parameter, by default to
+        # be consistent with the `where` method of `DataArray` and `Dataset`.
+        # Coordinate attributes must not be affected by this, so we let
+        # apply_ufunc combine them with "override" and set the data attrs
+        # from x afterwards.
+        result = apply_ufunc(
+            duck_array_ops.where,
+            cond,
+            x,
+            y,
+            join="exact",
+            dataset_join="exact",
+            dask="allowed",
+            keep_attrs="override",
+        )
+        if hasattr(result, "attrs"):
+            result.attrs = dict(getattr(x, "attrs", {}))
+        return result
 
     # alignment for three arguments is complicated, so don't support it yet
     return apply_ufunc(
````

`embeddings-v1`: unresolved, reuse recall 0.00, scope recall 1.00, exit status Submitted; listed functions its patch calls: `where`, `DataWithCoords.where`, `GroupBy.where`.

````diff
diff --git a/xarray/core/computation.py b/xarray/core/computation.py
index 3f7e8f74..da89d4a8 100644
--- a/xarray/core/computation.py
+++ b/xarray/core/computation.py
@@ -1857,16 +1857,20 @@ def where(cond, x, y, keep_attrs=None):
     """
     if keep_attrs is None:
         keep_attrs = _get_keep_attrs(default=False)
-    if keep_attrs is True:
-        # keep the attributes of x, the second parameter, by default to
-        # be consistent with the `where` method of `DataArray` and `Dataset`
-        keep_attrs = lambda attrs, context: getattr(x, "attrs", {})
+    if isinstance(keep_attrs, bool):
+        keep_attrs = "override" if keep_attrs and hasattr(x, "attrs") else "drop"
+
+    def _where(x_, cond_, y_):
+        return duck_array_ops.where(cond_, x_, y_)
 
-    # alignment for three arguments is complicated, so don't support it yet
+    # alignment for three arguments is complicated, so don't support it yet.
+    # ``x`` is passed first so that, with ``keep_attrs="override"``, the attrs
+    # of ``x`` are kept for both the data and the coordinates (the first
+    # argument's attrs take priority when merging).
     return apply_ufunc(
-        duck_array_ops.where,
-        cond,
+        _where,
         x,
+        cond,
         y,
         join="exact",
         dataset_join="exact",
````

### [django__django-16333](https://github.com/django/django/pull/16333)

Django auth: UserCreationForm does not save the data of many-to-many form fields.

Golden set: `save_m2m`. The list `embeddings-v1` saw:

1. `UserCreationForm.save(self, commit=True)`
2. `ManyToManyField.save_form_data(self, instance, data)`
3. `BaseModelForm._save_m2m(self)`
4. `BaseModelFormSet.save.<locals>.save_m2m()` (golden)
5. `UserAdmin.get_form(self, request, obj=None, **kwargs)`

`baseline-v1`: resolved, reuse recall 1.00, scope recall 1.00, exit status Submitted; listed functions its patch calls: `BaseModelFormSet.save.<locals>.save_m2m`.

````diff
diff --git a/django/contrib/auth/forms.py b/django/contrib/auth/forms.py
index d73d1c8495..4c9a4f5556 100644
--- a/django/contrib/auth/forms.py
+++ b/django/contrib/auth/forms.py
@@ -141,6 +141,7 @@ class UserCreationForm(forms.ModelForm):
         user.set_password(self.cleaned_data["password1"])
         if commit:
             user.save()
+            self.save_m2m()
         return user
````

`embeddings-v1`: resolved, reuse recall 0.00, scope recall 1.00, exit status Submitted; listed functions its patch calls: `BaseModelForm._save_m2m`.

````diff
diff --git a/django/contrib/auth/forms.py b/django/contrib/auth/forms.py
index d73d1c8495..ffa9109be8 100644
--- a/django/contrib/auth/forms.py
+++ b/django/contrib/auth/forms.py
@@ -141,6 +141,7 @@ class UserCreationForm(forms.ModelForm):
         user.set_password(self.cleaned_data["password1"])
         if commit:
             user.save()
+            self._save_m2m()
         return user
````

<!-- examples:end -->
