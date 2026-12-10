using System;
using System.Collections.Generic;
using System.Globalization;
using System.Text;
using UnityEngine;

public class MujocoStaticSceneLoader : MonoBehaviour
{
    public enum MeshLoadingMode
    {
        ObjTextDebugThenUnityImporter,
        UnityImporterThenObjTextDebug,
        UnityImporterOnly,
        ObjTextDebugOnly
    }

    public enum UnityImporterMeshSource
    {
        UnityAxesPreMirrorXNoBake,
        UnityAxesNoBake,
        UnityAxesWithUnityBake,
        MujocoAxesNoBake,
        MujocoAxesWithUnityBake,
        AutoMatchObjText
    }

    public enum StartupPoseSourceMode
    {
        UsePreferWorldPoseFlag,
        PreferWorldPose,
        PreferBodyPose,
        WorldPoseOnly,
        BodyPoseOnly,
        AssignedInitialPoseOnly,
        None
    }

    [Header("Scene Sources")]
    public TextAsset manifestJson;
    public TextAsset initialPoseJson;
    public TextAsset bodyPoseJson;
    public TextAsset worldPoseJson;
    public string manifestResourcePath = "MujocoStaticScene/scene_manifest";
    public string initialPoseResourcePath = "MujocoStaticScene/Poses/lift_bodies_after_reset";
    public string bodyPoseResourcePath = "MujocoStaticScene/Poses/lift_bodies_after_reset";
    public string worldPoseResourcePath = "MujocoStaticScene/Poses/lift_body_poses_after_reset_world";
    public StartupPoseSourceMode startupPoseSource = StartupPoseSourceMode.UsePreferWorldPoseFlag;
    public bool preferWorldPoseOnStart = true;

    [Header("Scene Root")]
    public Transform sceneRoot;
    public bool applyPosesRelativeToSceneRoot = true;
    public bool loadOnStart = true;
    public bool destroyExistingSceneOnInitialize = true;
    public bool removeImportedColliders = true;
    public bool renderOnlyVisualGroup = true;
    public int visualGeomGroup = 1;

    [Header("Visibility")]
    public string[] hiddenGeomNames;
    public string[] hiddenMeshNames;
    public string[] hiddenNameContains;

    [Header("Fallbacks")]
    public Material fallbackMaterial;
    public bool createFallbackGeometryForMissingMeshes = true;
    public MeshLoadingMode meshLoadingMode = MeshLoadingMode.ObjTextDebugThenUnityImporter;
    public UnityImporterMeshSource unityImporterMeshSource = UnityImporterMeshSource.AutoMatchObjText;
    public bool preferObjTextMeshes = true;
    public bool preserveUnityImportedPrefabHierarchy = true;
    public bool useUnityImportedModelPrefabRoot = false;
    public bool rejectUnityImporterOnBoundsMismatch = false;
    public Vector3 unityImporterLocalEulerCorrection = Vector3.zero;
    public Vector3 unityImporterLocalScaleCorrection = Vector3.one;
    public bool logMeshLoadingDecisions = false;
    public string meshLoadingLogNameFilter = "";

    private SceneManifest manifest;
    private readonly Dictionary<string, Transform> bodyTransforms = new Dictionary<string, Transform>();
    private readonly Dictionary<string, Transform> geomTransforms = new Dictionary<string, Transform>();
    private readonly Dictionary<string, Material> materialCache = new Dictionary<string, Material>();
    private readonly Dictionary<string, GeomEntry> manifestGeomByName = new Dictionary<string, GeomEntry>();
    private readonly Dictionary<string, string> meshResourceByName = new Dictionary<string, string>();
    private readonly Dictionary<string, string> meshImporterResourceByName = new Dictionary<string, string>();
    private readonly Dictionary<string, string> meshMujocoAxesNoBakeResourceByName = new Dictionary<string, string>();
    private readonly Dictionary<string, string> meshUnityAxesWithBakeResourceByName = new Dictionary<string, string>();
    private readonly Dictionary<string, string> meshUnityAxesPreMirrorXNoBakeResourceByName = new Dictionary<string, string>();
    private readonly Dictionary<string, string> meshTextResourceByName = new Dictionary<string, string>();
    private readonly Dictionary<string, Mesh> meshObjTextCacheByPath = new Dictionary<string, Mesh>();
    private static readonly char[] ObjTokenSeparators = { ' ', '\t' };
    private static readonly string[] BodyPoseFallbackResourcePaths =
    {
        "MujocoStaticScene/Poses/lift_bodies_after_reset",
        "MujocoStaticScene/Poses/lift_body_poses_after_reset"
    };
    private bool sceneBuiltFromWorldAssets;

    private void Start()
    {
        if (!loadOnStart)
        {
            return;
        }

        TextAsset poseSource = ResolveStartupPoseSource();
        InitializeScene(poseSource != null ? poseSource.text : null);
    }

    [ContextMenu("Reload MuJoCo Static Scene")]
    private void ReloadSceneFromInspector()
    {
        manifest = null;
        TextAsset poseSource = ResolveStartupPoseSource();
        InitializeScene(poseSource != null ? poseSource.text : null);
    }

    [ContextMenu("Reload MuJoCo Static Scene/Using Body Pose")]
    private void ReloadSceneUsingBodyPoseFromInspector()
    {
        manifest = null;
        TextAsset poseSource = ResolveBodyPoseSource();
        InitializeScene(poseSource != null ? poseSource.text : null);
    }

    [ContextMenu("Reload MuJoCo Static Scene/Using World Pose")]
    private void ReloadSceneUsingWorldPoseFromInspector()
    {
        manifest = null;
        TextAsset poseSource = ResolveWorldPoseSource();
        InitializeScene(poseSource != null ? poseSource.text : null);
    }

    private TextAsset ResolveStartupPoseSource()
    {
        switch (startupPoseSource)
        {
            case StartupPoseSourceMode.None:
                return null;
            case StartupPoseSourceMode.AssignedInitialPoseOnly:
                return ResolveInitialPoseSource();
            case StartupPoseSourceMode.BodyPoseOnly:
                return ResolveBodyPoseSource();
            case StartupPoseSourceMode.WorldPoseOnly:
                return ResolveWorldPoseSource();
            case StartupPoseSourceMode.PreferBodyPose:
                return ResolveFirstAvailable(ResolveBodyPoseSource(), ResolveWorldPoseSource(), ResolveInitialPoseSource());
            case StartupPoseSourceMode.PreferWorldPose:
                return ResolveFirstAvailable(ResolveWorldPoseSource(), ResolveBodyPoseSource(), ResolveInitialPoseSource());
            case StartupPoseSourceMode.UsePreferWorldPoseFlag:
            default:
                if (initialPoseJson != null)
                {
                    return initialPoseJson;
                }

                return preferWorldPoseOnStart
                    ? ResolveFirstAvailable(ResolveWorldPoseSource(), ResolveBodyPoseSource())
                    : ResolveFirstAvailable(ResolveBodyPoseSource(), ResolveWorldPoseSource());
        }
    }

    private TextAsset ResolveInitialPoseSource()
    {
        return ResolveTextAsset(initialPoseJson, initialPoseResourcePath);
    }

    private TextAsset ResolveBodyPoseSource()
    {
        TextAsset source = ResolveTextAsset(bodyPoseJson, bodyPoseResourcePath);
        if (source != null)
        {
            return source;
        }

        for (int i = 0; i < BodyPoseFallbackResourcePaths.Length; i++)
        {
            if (!string.IsNullOrWhiteSpace(bodyPoseResourcePath)
                && bodyPoseResourcePath == BodyPoseFallbackResourcePaths[i])
            {
                continue;
            }

            source = Resources.Load<TextAsset>(BodyPoseFallbackResourcePaths[i]);
            if (source != null)
            {
                return source;
            }
        }

        return null;
    }

    private TextAsset ResolveWorldPoseSource()
    {
        return ResolveTextAsset(worldPoseJson, worldPoseResourcePath);
    }

    private static TextAsset ResolveTextAsset(TextAsset assignedAsset, string resourcePath)
    {
        if (assignedAsset != null)
        {
            return assignedAsset;
        }

        return string.IsNullOrWhiteSpace(resourcePath) ? null : Resources.Load<TextAsset>(resourcePath);
    }

    private static TextAsset ResolveFirstAvailable(params TextAsset[] sources)
    {
        for (int i = 0; i < sources.Length; i++)
        {
            if (sources[i] != null)
            {
                return sources[i];
            }
        }

        return null;
    }

    public void InitializeScene(string poseJson)
    {
        LoadManifestIfNeeded();

        if (!string.IsNullOrWhiteSpace(poseJson))
        {
            Dictionary<string, object> poseMap = MiniJson.Deserialize(poseJson) as Dictionary<string, object>;
            if (IsWorldAssetPose(poseMap))
            {
                BuildSceneFromWorldAssets(poseMap);
                return;
            }
        }

        BuildSceneFromManifest();

        if (!string.IsNullOrWhiteSpace(poseJson))
        {
            ApplyPoseJson(poseJson);
        }
    }

    public void InitializeScene(TextAsset poseJsonAsset)
    {
        InitializeScene(poseJsonAsset != null ? poseJsonAsset.text : null);
    }

    public void ApplyPoseBytes(byte[] poseJsonBytes)
    {
        if (poseJsonBytes == null || poseJsonBytes.Length == 0)
        {
            return;
        }

        ApplyPoseJson(Encoding.UTF8.GetString(poseJsonBytes));
    }

    public void ApplyPoseJson(string poseJson)
    {
        ApplyPoseJson(poseJson, null);
    }

    private void ApplyPoseJson(string poseJson, string[] ignoredBodyNames)
    {
        if (string.IsNullOrWhiteSpace(poseJson))
        {
            return;
        }

        Dictionary<string, object> poseMap = MiniJson.Deserialize(poseJson) as Dictionary<string, object>;
        if (poseMap == null)
        {
            Debug.LogWarning("Pose JSON did not parse as an object.");
            return;
        }

        LoadManifestIfNeeded();

        if (IsWorldAssetPose(poseMap))
        {
            if (!sceneBuiltFromWorldAssets || geomTransforms.Count == 0)
            {
                BuildSceneFromWorldAssets(poseMap);
                return;
            }

            ApplyWorldAssetPose(poseMap, true);
            return;
        }

        if (manifest == null || bodyTransforms.Count == 0 || sceneBuiltFromWorldAssets)
        {
            BuildSceneFromManifest();
        }

        ApplyBodyPoseMap(poseMap, ignoredBodyNames);
    }

    private void ApplyBodyPoseMap(Dictionary<string, object> poseMap)
    {
        ApplyBodyPoseMap(poseMap, null);
    }

    private void ApplyBodyPoseMap(Dictionary<string, object> poseMap, string[] ignoredBodyNames)
    {
        if (poseMap == null)
        {
            return;
        }

        HashSet<string> ignoredBodies = CreateNameSet(ignoredBodyNames);
        foreach (KeyValuePair<string, object> pair in poseMap)
        {
            if (ignoredBodies != null && ignoredBodies.Contains(pair.Key))
            {
                continue;
            }

            Transform bodyTransform;
            if (!bodyTransforms.TryGetValue(pair.Key, out bodyTransform))
            {
                continue;
            }

            Dictionary<string, object> pose = pair.Value as Dictionary<string, object>;
            if (pose == null)
            {
                continue;
            }

            float[] pos;
            Vector3? convertedPosition = null;
            if (TryReadFloatArray(pose, "pos", 3, out pos))
            {
                convertedPosition = ConvertMjPosition(pos);
            }

            float[] quat;
            Quaternion? convertedRotation = null;
            if (TryReadFloatArray(pose, "quat_wxyz", 4, out quat))
            {
                convertedRotation = ConvertMjQuaternionWxyz(quat);
            }

            ApplyPoseToTransform(
                bodyTransform,
                convertedPosition,
                convertedRotation
            );
        }
    }

    public void UpdateSceneFromJson(string poseJson)
    {
        ApplyPoseJson(poseJson);
    }

    public void UpdateSceneFromJson(string poseJson, string[] ignoredBodyNames)
    {
        ApplyPoseJson(poseJson, ignoredBodyNames);
    }

    public void UpdateSceneFromBytes(byte[] poseJsonBytes)
    {
        ApplyPoseBytes(poseJsonBytes);
    }

    private static HashSet<string> CreateNameSet(string[] names)
    {
        if (names == null || names.Length == 0)
        {
            return null;
        }

        HashSet<string> nameSet = new HashSet<string>();
        for (int i = 0; i < names.Length; i++)
        {
            if (!string.IsNullOrWhiteSpace(names[i]))
            {
                nameSet.Add(names[i]);
            }
        }

        return nameSet.Count == 0 ? null : nameSet;
    }

    private void LoadManifestIfNeeded()
    {
        if (manifest != null)
        {
            return;
        }

        TextAsset source = manifestJson;
        if (source == null && !string.IsNullOrWhiteSpace(manifestResourcePath))
        {
            source = Resources.Load<TextAsset>(manifestResourcePath);
        }

        if (source == null)
        {
            throw new InvalidOperationException("No MuJoCo static scene manifest was assigned or found in Resources.");
        }

        manifest = JsonUtility.FromJson<SceneManifest>(source.text);
        if (manifest == null || manifest.geoms == null)
        {
            throw new InvalidOperationException("Failed to parse MuJoCo static scene manifest.");
        }

        meshResourceByName.Clear();
        meshImporterResourceByName.Clear();
        meshMujocoAxesNoBakeResourceByName.Clear();
        meshUnityAxesWithBakeResourceByName.Clear();
        meshUnityAxesPreMirrorXNoBakeResourceByName.Clear();
        meshTextResourceByName.Clear();
        manifestGeomByName.Clear();
        for (int i = 0; i < manifest.geoms.Length; i++)
        {
            GeomEntry geom = manifest.geoms[i];
            if (geom != null && !string.IsNullOrWhiteSpace(geom.name))
            {
                manifestGeomByName[geom.name] = geom;
            }
        }

        if (manifest.meshes != null)
        {
            for (int i = 0; i < manifest.meshes.Length; i++)
            {
                MeshAsset mesh = manifest.meshes[i];
                if (mesh != null && !string.IsNullOrWhiteSpace(mesh.name))
                {
                    if (!string.IsNullOrWhiteSpace(mesh.resourcePath))
                    {
                        meshResourceByName[mesh.name] = mesh.resourcePath;
                    }

                    if (!string.IsNullOrWhiteSpace(mesh.importerResourcePath))
                    {
                        meshImporterResourceByName[mesh.name] = mesh.importerResourcePath;
                    }

                    if (!string.IsNullOrWhiteSpace(mesh.mujocoAxesNoBakeResourcePath))
                    {
                        meshMujocoAxesNoBakeResourceByName[mesh.name] = mesh.mujocoAxesNoBakeResourcePath;
                    }

                    if (!string.IsNullOrWhiteSpace(mesh.unityAxesWithUnityBakeResourcePath))
                    {
                        meshUnityAxesWithBakeResourceByName[mesh.name] = mesh.unityAxesWithUnityBakeResourcePath;
                    }

                    if (!string.IsNullOrWhiteSpace(mesh.unityAxesPreMirrorXNoBakeResourcePath))
                    {
                        meshUnityAxesPreMirrorXNoBakeResourceByName[mesh.name] = mesh.unityAxesPreMirrorXNoBakeResourcePath;
                    }

                    if (!string.IsNullOrWhiteSpace(mesh.textResourcePath))
                    {
                        meshTextResourceByName[mesh.name] = mesh.textResourcePath;
                    }
                }
            }
        }
    }

    private void BuildSceneFromManifest()
    {
        if (sceneRoot == null)
        {
            GameObject rootObject = new GameObject("MujocoStaticScene");
            sceneRoot = rootObject.transform;
        }

        if (destroyExistingSceneOnInitialize)
        {
            ClearChildren(sceneRoot);
        }

        bodyTransforms.Clear();
        geomTransforms.Clear();
        materialCache.Clear();
        sceneBuiltFromWorldAssets = false;
        bodyTransforms["world"] = sceneRoot;

        for (int i = 0; i < manifest.geoms.Length; i++)
        {
            GeomEntry geom = manifest.geoms[i];
            if (geom == null)
            {
                continue;
            }

            Transform bodyTransform = GetOrCreateBodyTransform(geom.bodyName);
            ApplyMeshResourcePaths(geom);
            GameObject geomObject = CreateGeomObject(geom);
            geomObject.name = string.IsNullOrWhiteSpace(geom.name) ? "geom" : geom.name;
            geomObject.transform.SetParent(bodyTransform, false);
            geomObject.transform.localPosition = ConvertMjPosition(GetLocalGeomPosition(geom), true);
            geomObject.transform.localRotation = ConvertMjQuaternionWxyz(GetLocalGeomQuaternion(geom));

            Vector3 primitiveScale = GetPrimitiveScale(geom);
            if (primitiveScale != Vector3.zero)
            {
                geomObject.transform.localScale = primitiveScale;
            }

            AssignMaterial(geomObject, geom);
            geomTransforms[geomObject.name] = geomObject.transform;
        }
    }

    private void BuildSceneFromWorldAssets(Dictionary<string, object> worldPose)
    {
        if (sceneRoot == null)
        {
            GameObject rootObject = new GameObject("MujocoStaticScene");
            sceneRoot = rootObject.transform;
        }

        if (destroyExistingSceneOnInitialize || !sceneBuiltFromWorldAssets)
        {
            ClearChildren(sceneRoot);
        }

        bodyTransforms.Clear();
        geomTransforms.Clear();
        materialCache.Clear();
        sceneBuiltFromWorldAssets = true;
        bodyTransforms["world"] = sceneRoot;

        ApplyWorldAssetPose(worldPose, true);
    }

    private void ApplyWorldAssetPose(Dictionary<string, object> worldPose, bool createMissingGeoms)
    {
        List<object> assets;
        if (!TryReadObjectList(worldPose, "assets", out assets))
        {
            Debug.LogWarning("World pose JSON did not contain an assets array.");
            return;
        }

        for (int i = 0; i < assets.Count; i++)
        {
            Dictionary<string, object> asset = assets[i] as Dictionary<string, object>;
            if (asset == null)
            {
                continue;
            }

            GeomEntry geom = CreateGeomFromWorldAsset(asset);
            if (geom == null || !ShouldRenderGeomGroup(geom.group))
            {
                continue;
            }

            Transform geomTransform;
            if (!geomTransforms.TryGetValue(geom.name, out geomTransform))
            {
                if (!createMissingGeoms)
                {
                    continue;
                }

                GameObject geomObject = CreateGeomObject(geom);
                geomObject.name = string.IsNullOrWhiteSpace(geom.name) ? "geom" : geom.name;
                geomObject.transform.SetParent(sceneRoot, false);

                Vector3 primitiveScale = GetPrimitiveScale(geom);
                if (primitiveScale != Vector3.zero)
                {
                    geomObject.transform.localScale = primitiveScale;
                }

                AssignMaterial(geomObject, geom);
                geomTransform = geomObject.transform;
                geomTransforms[geom.name] = geomTransform;
            }

            ApplyWorldGeomTransform(geomTransform, geom);
        }
    }

    private GeomEntry CreateGeomFromWorldAsset(Dictionary<string, object> asset)
    {
        string geomName = ReadString(asset, "geom_name");
        if (string.IsNullOrWhiteSpace(geomName))
        {
            return null;
        }

        GeomEntry geom = new GeomEntry();
        geom.name = geomName;
        geom.bodyName = ReadString(asset, "body_name");
        geom.type = ReadString(asset, "geom_type");
        geom.group = ReadInt(asset, "group", 0);
        geom.mesh = ReadString(asset, "mesh_name");
        geom.material = ReadString(asset, "material_name");
        TryReadFloatArray(asset, "world_pos", 3, out geom.pos);
        TryReadFloatArray(asset, "world_quat_wxyz", 4, out geom.quat_wxyz);
        TryReadFloatArray(asset, "world_rot_matrix_rowmajor", 9, out geom.world_rot_matrix_rowmajor);
        TryReadFloatArray(asset, "size", out geom.size);
        TryReadFloatArray(asset, "rgba", out geom.rgba);

        ApplyManifestVisualMetadata(geom);
        ApplyMeshResourcePaths(geom);

        return geom;
    }

    private void ApplyManifestVisualMetadata(GeomEntry geom)
    {
        if (geom == null || string.IsNullOrWhiteSpace(geom.name))
        {
            return;
        }

        GeomEntry manifestGeom;
        if (!manifestGeomByName.TryGetValue(geom.name, out manifestGeom) || manifestGeom == null)
        {
            return;
        }

        if (string.IsNullOrWhiteSpace(geom.material))
        {
            geom.material = manifestGeom.material;
        }

        if (IsMissingFloatArray(geom.rgba) && !IsMissingFloatArray(manifestGeom.rgba))
        {
            geom.rgba = manifestGeom.rgba;
        }

        if (string.IsNullOrWhiteSpace(geom.mesh))
        {
            geom.mesh = manifestGeom.mesh;
        }
    }

    private void ApplyMeshResourcePaths(GeomEntry geom)
    {
        if (geom == null || string.IsNullOrWhiteSpace(geom.mesh))
        {
            return;
        }

        string meshResourcePath;
        if (string.IsNullOrWhiteSpace(geom.meshResourcePath)
            && meshResourceByName.TryGetValue(geom.mesh, out meshResourcePath))
        {
            geom.meshResourcePath = meshResourcePath;
        }

        string meshImporterResourcePath;
        if (string.IsNullOrWhiteSpace(geom.meshImporterResourcePath)
            && meshImporterResourceByName.TryGetValue(geom.mesh, out meshImporterResourcePath))
        {
            geom.meshImporterResourcePath = meshImporterResourcePath;
        }

        string meshMujocoAxesNoBakeResourcePath;
        if (string.IsNullOrWhiteSpace(geom.meshMujocoAxesNoBakeResourcePath)
            && meshMujocoAxesNoBakeResourceByName.TryGetValue(geom.mesh, out meshMujocoAxesNoBakeResourcePath))
        {
            geom.meshMujocoAxesNoBakeResourcePath = meshMujocoAxesNoBakeResourcePath;
        }

        string meshUnityAxesWithUnityBakeResourcePath;
        if (string.IsNullOrWhiteSpace(geom.meshUnityAxesWithUnityBakeResourcePath)
            && meshUnityAxesWithBakeResourceByName.TryGetValue(geom.mesh, out meshUnityAxesWithUnityBakeResourcePath))
        {
            geom.meshUnityAxesWithUnityBakeResourcePath = meshUnityAxesWithUnityBakeResourcePath;
        }

        string meshUnityAxesPreMirrorXNoBakeResourcePath;
        if (string.IsNullOrWhiteSpace(geom.meshUnityAxesPreMirrorXNoBakeResourcePath)
            && meshUnityAxesPreMirrorXNoBakeResourceByName.TryGetValue(geom.mesh, out meshUnityAxesPreMirrorXNoBakeResourcePath))
        {
            geom.meshUnityAxesPreMirrorXNoBakeResourcePath = meshUnityAxesPreMirrorXNoBakeResourcePath;
        }

        string meshTextResourcePath;
        if (string.IsNullOrWhiteSpace(geom.meshTextResourcePath)
            && meshTextResourceByName.TryGetValue(geom.mesh, out meshTextResourcePath))
        {
            geom.meshTextResourcePath = meshTextResourcePath;
        }
    }

    private void ApplyWorldGeomTransform(Transform geomTransform, GeomEntry geom)
    {
        Vector3 convertedPosition = ConvertMjPosition(geom.pos);
        Quaternion convertedRotation;
        if (geom.world_rot_matrix_rowmajor != null && geom.world_rot_matrix_rowmajor.Length >= 9)
        {
            convertedRotation = ConvertMjMatrixRowMajor(geom.world_rot_matrix_rowmajor);
        }
        else
        {
            convertedRotation = ConvertMjQuaternionWxyz(geom.quat_wxyz);
        }

        ApplyPoseToTransform(
            geomTransform,
            convertedPosition,
            convertedRotation
        );
    }

    private void ApplyPoseToTransform(
        Transform target,
        Vector3? position,
        Quaternion? rotation)
    {
        if (target == null)
        {
            return;
        }

        bool useSceneRootSpace =
            applyPosesRelativeToSceneRoot &&
            sceneRoot != null &&
            target != sceneRoot &&
            target.IsChildOf(sceneRoot);

        if (position.HasValue)
        {
            if (useSceneRootSpace)
            {
                target.localPosition = position.Value;
            }
            else
            {
                target.position = position.Value;
            }
        }

        if (rotation.HasValue)
        {
            if (useSceneRootSpace)
            {
                target.localRotation = rotation.Value;
            }
            else
            {
                target.rotation = rotation.Value;
            }
        }
    }

    private bool ShouldRenderGeomGroup(int group)
    {
        return !renderOnlyVisualGroup || group == visualGeomGroup;
    }

    private bool ShouldHideGeom(GeomEntry geom)
    {
        if (geom == null)
        {
            return false;
        }

        return ContainsName(hiddenGeomNames, geom.name)
            || ContainsName(hiddenMeshNames, geom.mesh)
            || ContainsNameFragment(hiddenNameContains, geom.name)
            || ContainsNameFragment(hiddenNameContains, geom.mesh);
    }

    private static bool ContainsName(string[] names, string value)
    {
        if (names == null || names.Length == 0 || string.IsNullOrWhiteSpace(value))
        {
            return false;
        }

        for (int i = 0; i < names.Length; i++)
        {
            if (!string.IsNullOrWhiteSpace(names[i])
                && string.Equals(names[i].Trim(), value, StringComparison.OrdinalIgnoreCase))
            {
                return true;
            }
        }

        return false;
    }

    private static bool ContainsNameFragment(string[] fragments, string value)
    {
        if (fragments == null || fragments.Length == 0 || string.IsNullOrWhiteSpace(value))
        {
            return false;
        }

        for (int i = 0; i < fragments.Length; i++)
        {
            if (!string.IsNullOrWhiteSpace(fragments[i])
                && value.IndexOf(fragments[i].Trim(), StringComparison.OrdinalIgnoreCase) >= 0)
            {
                return true;
            }
        }

        return false;
    }

    private bool ShouldUseCompiledGeomPose(GeomEntry geom)
    {
        if (manifest == null || geom == null || string.IsNullOrWhiteSpace(geom.mesh))
        {
            return false;
        }

        string exportSource = manifest.meshExportSource ?? string.Empty;
        return exportSource.Equals("compiled-frame", StringComparison.OrdinalIgnoreCase)
            || exportSource.Equals("compiled", StringComparison.OrdinalIgnoreCase);
    }

    private float[] GetLocalGeomPosition(GeomEntry geom)
    {
        if (ShouldUseCompiledGeomPose(geom) && geom.compiled_pos != null && geom.compiled_pos.Length >= 3)
        {
            return geom.compiled_pos;
        }

        return geom.pos;
    }

    private float[] GetLocalGeomQuaternion(GeomEntry geom)
    {
        if (ShouldUseCompiledGeomPose(geom) && geom.compiled_quat_wxyz != null && geom.compiled_quat_wxyz.Length >= 4)
        {
            return geom.compiled_quat_wxyz;
        }

        return geom.quat_wxyz;
    }

    private static bool IsWorldAssetPose(Dictionary<string, object> poseMap)
    {
        if (poseMap == null)
        {
            return false;
        }

        object assets;
        return poseMap.TryGetValue("assets", out assets) && assets is List<object>;
    }

    private Transform GetOrCreateBodyTransform(string bodyName)
    {
        if (string.IsNullOrWhiteSpace(bodyName))
        {
            bodyName = "world";
        }

        Transform bodyTransform;
        if (bodyTransforms.TryGetValue(bodyName, out bodyTransform))
        {
            return bodyTransform;
        }

        GameObject bodyObject = new GameObject(bodyName);
        bodyObject.transform.SetParent(sceneRoot, false);
        bodyTransforms[bodyName] = bodyObject.transform;
        return bodyObject.transform;
    }

    private GameObject CreateGeomObject(GeomEntry geom)
    {
        if (ShouldHideGeom(geom))
        {
            return new GameObject(string.IsNullOrWhiteSpace(geom.name) ? "geom" : geom.name);
        }

        string geomType = string.IsNullOrWhiteSpace(geom.type) ? "sphere" : geom.type.ToLowerInvariant();
        if (geomType == "mesh")
        {
            MeshLoadingMode effectiveMode = meshLoadingMode;
            if (meshLoadingMode == MeshLoadingMode.ObjTextDebugThenUnityImporter && !preferObjTextMeshes)
            {
                effectiveMode = MeshLoadingMode.UnityImporterThenObjTextDebug;
            }

            bool tryUnityImporterFirst = effectiveMode == MeshLoadingMode.UnityImporterThenObjTextDebug
                || effectiveMode == MeshLoadingMode.UnityImporterOnly;

            if (tryUnityImporterFirst)
            {
                GameObject importedMeshObject = CreateUnityImportedMeshObject(geom);
                if (importedMeshObject != null)
                {
                    return importedMeshObject;
                }

                if (effectiveMode == MeshLoadingMode.UnityImporterOnly)
                {
                    Debug.LogWarning("Missing Unity-imported mesh resource for geom: " + geom.name + " at " + geom.meshResourcePath);
                    return createFallbackGeometryForMissingMeshes
                        ? GameObject.CreatePrimitive(PrimitiveType.Cube)
                        : new GameObject(geom.name);
                }
            }

            if ((effectiveMode == MeshLoadingMode.ObjTextDebugThenUnityImporter
                    || effectiveMode == MeshLoadingMode.ObjTextDebugOnly
                    || effectiveMode == MeshLoadingMode.UnityImporterThenObjTextDebug)
                && !string.IsNullOrWhiteSpace(geom.meshTextResourcePath))
            {
                GameObject objTextMeshObject = CreateObjTextMeshObject(geom);
                if (objTextMeshObject != null)
                {
                    return objTextMeshObject;
                }
            }

            if (effectiveMode != MeshLoadingMode.ObjTextDebugOnly)
            {
                GameObject importedMeshObject = CreateUnityImportedMeshObject(geom);
                if (importedMeshObject != null)
                {
                    return importedMeshObject;
                }
            }

            Debug.LogWarning("Missing mesh resource for geom: " + geom.name + " at " + geom.meshResourcePath);
            return createFallbackGeometryForMissingMeshes
                ? GameObject.CreatePrimitive(PrimitiveType.Cube)
                : new GameObject(geom.name);
        }

        if (geomType == "box")
        {
            return GameObject.CreatePrimitive(PrimitiveType.Cube);
        }
        if (geomType == "sphere")
        {
            return GameObject.CreatePrimitive(PrimitiveType.Sphere);
        }
        if (geomType == "cylinder")
        {
            return GameObject.CreatePrimitive(PrimitiveType.Cylinder);
        }
        if (geomType == "capsule")
        {
            return GameObject.CreatePrimitive(PrimitiveType.Capsule);
        }
        if (geomType == "plane")
        {
            return GameObject.CreatePrimitive(PrimitiveType.Plane);
        }

        Debug.LogWarning("Unsupported MuJoCo geom type '" + geom.type + "' on " + geom.name + ". Using cube fallback.");
        return GameObject.CreatePrimitive(PrimitiveType.Cube);
    }

    private struct ImporterCandidate
    {
        public readonly string label;
        public readonly string resourcePath;

        public ImporterCandidate(string label, string resourcePath)
        {
            this.label = label;
            this.resourcePath = resourcePath;
        }
    }

    private GameObject CreateUnityImportedMeshObject(GeomEntry geom)
    {
        List<ImporterCandidate> candidates = GetUnityImporterCandidates(geom);
        for (int i = 0; i < candidates.Count; i++)
        {
            ImporterCandidate candidate = candidates[i];
            if (string.IsNullOrWhiteSpace(candidate.resourcePath))
            {
                continue;
            }

            if (preserveUnityImportedPrefabHierarchy)
            {
                GameObject prefabWrapper = CreateUnityImportedPrefabHierarchyObject(geom, candidate.resourcePath);
                if (prefabWrapper != null)
                {
                    GameObject accepted = ValidateUnityImportedObjectOrFallback(
                        geom,
                        prefabWrapper,
                        candidate,
                        "Unity imported prefab hierarchy");
                    if (accepted != null)
                    {
                        return accepted;
                    }
                }
            }

            Mesh[] meshes = Resources.LoadAll<Mesh>(candidate.resourcePath);
            if (meshes.Length == 1)
            {
                GameObject meshObject = new GameObject(geom.name);
                MeshFilter filter = meshObject.AddComponent<MeshFilter>();
                MeshRenderer renderer = meshObject.AddComponent<MeshRenderer>();
                filter.sharedMesh = meshes[0];
                renderer.sharedMaterial = GetFallbackMaterial();
                GameObject accepted = ValidateUnityImportedObjectOrFallback(
                    geom,
                    meshObject,
                    candidate,
                    "Unity imported mesh subasset");
                if (accepted != null)
                {
                    return accepted;
                }
            }
            else if (meshes.Length > 1)
            {
                GameObject meshRoot = new GameObject(geom.name);
                for (int meshIndex = 0; meshIndex < meshes.Length; meshIndex++)
                {
                    GameObject child = new GameObject(meshes[meshIndex].name);
                    child.transform.SetParent(meshRoot.transform, false);
                    MeshFilter filter = child.AddComponent<MeshFilter>();
                    MeshRenderer renderer = child.AddComponent<MeshRenderer>();
                    filter.sharedMesh = meshes[meshIndex];
                    renderer.sharedMaterial = GetFallbackMaterial();
                }

                GameObject accepted = ValidateUnityImportedObjectOrFallback(
                    geom,
                    meshRoot,
                    candidate,
                    "Unity imported mesh subassets");
                if (accepted != null)
                {
                    return accepted;
                }
            }

            if (useUnityImportedModelPrefabRoot)
            {
                GameObject prefab = Resources.Load<GameObject>(candidate.resourcePath);
                if (prefab != null)
                {
                    GameObject instance = Instantiate(prefab);
                    instance.name = string.IsNullOrWhiteSpace(geom.name) ? prefab.name : geom.name;
                    if (removeImportedColliders)
                    {
                        RemoveColliders(instance);
                    }

                    GameObject accepted = ValidateUnityImportedObjectOrFallback(
                        geom,
                        instance,
                        candidate,
                        "Unity imported model prefab");
                    if (accepted != null)
                    {
                        return accepted;
                    }
                }
            }
        }

        return null;
    }

    private GameObject CreateUnityImportedPrefabHierarchyObject(GeomEntry geom, string importerResourcePath)
    {
        GameObject prefab = !string.IsNullOrWhiteSpace(importerResourcePath)
            ? Resources.Load<GameObject>(importerResourcePath)
            : null;
        if (prefab == null)
        {
            return null;
        }

        GameObject wrapper = new GameObject(string.IsNullOrWhiteSpace(geom.name) ? prefab.name : geom.name);
        GameObject instance = Instantiate(prefab, wrapper.transform, false);
        instance.name = prefab.name + "_imported";
        if (removeImportedColliders)
        {
            RemoveColliders(instance);
        }

        return wrapper;
    }

    private List<ImporterCandidate> GetUnityImporterCandidates(GeomEntry geom)
    {
        List<ImporterCandidate> candidates = new List<ImporterCandidate>();
        if (geom == null)
        {
            return candidates;
        }

        if (unityImporterMeshSource == UnityImporterMeshSource.AutoMatchObjText)
        {
            AddImporterCandidate(candidates, "UnityAxesPreMirrorXNoBake", geom.meshUnityAxesPreMirrorXNoBakeResourcePath);
            AddImporterCandidate(candidates, "UnityAxesNoBake", geom.meshResourcePath);
            AddImporterCandidate(candidates, "UnityAxesWithUnityBake", geom.meshUnityAxesWithUnityBakeResourcePath);
            AddImporterCandidate(candidates, "MujocoAxesNoBake", geom.meshMujocoAxesNoBakeResourcePath);
            AddImporterCandidate(candidates, "MujocoAxesWithUnityBake", geom.meshImporterResourcePath);
            return candidates;
        }

        if (unityImporterMeshSource == UnityImporterMeshSource.UnityAxesWithUnityBake)
        {
            AddImporterCandidate(candidates, "UnityAxesWithUnityBake", geom.meshUnityAxesWithUnityBakeResourcePath);
            return candidates;
        }

        if (unityImporterMeshSource == UnityImporterMeshSource.UnityAxesPreMirrorXNoBake)
        {
            AddImporterCandidate(candidates, "UnityAxesPreMirrorXNoBake", geom.meshUnityAxesPreMirrorXNoBakeResourcePath);
            return candidates;
        }

        if (unityImporterMeshSource == UnityImporterMeshSource.MujocoAxesNoBake)
        {
            AddImporterCandidate(candidates, "MujocoAxesNoBake", geom.meshMujocoAxesNoBakeResourcePath);
            return candidates;
        }

        if (unityImporterMeshSource == UnityImporterMeshSource.MujocoAxesWithUnityBake)
        {
            AddImporterCandidate(candidates, "MujocoAxesWithUnityBake", geom.meshImporterResourcePath);
            return candidates;
        }

        AddImporterCandidate(candidates, "UnityAxesNoBake", geom.meshResourcePath);
        return candidates;
    }

    private static void AddImporterCandidate(List<ImporterCandidate> candidates, string label, string resourcePath)
    {
        if (string.IsNullOrWhiteSpace(resourcePath))
        {
            return;
        }

        for (int i = 0; i < candidates.Count; i++)
        {
            if (candidates[i].resourcePath == resourcePath)
            {
                return;
            }
        }

        candidates.Add(new ImporterCandidate(label, resourcePath));
    }

    private GameObject ValidateUnityImportedObjectOrFallback(
        GeomEntry geom,
        GameObject importedObject,
        ImporterCandidate candidate,
        string source)
    {
        Mesh expectedObjTextMesh = LoadKnownGoodObjTextMesh(geom);
        string rejectionReason;
        if (!UnityImportedObjectMatchesObjTextMesh(expectedObjTextMesh, importedObject, out rejectionReason))
        {
            string message = source + " [" + candidate.label + "] from " + candidate.resourcePath
                + " bounds mismatch: " + rejectionReason;
            bool rejectMismatch = unityImporterMeshSource == UnityImporterMeshSource.AutoMatchObjText
                || rejectUnityImporterOnBoundsMismatch;
            if (rejectMismatch)
            {
                LogMeshLoadingDecision(geom, message + " rejected");
                DestroyCreatedObject(importedObject);
                return null;
            }

            LogMeshLoadingDecision(geom, message + " accepted");
            return ApplyUnityImporterLocalCorrection(importedObject, geom.name);
        }

        LogMeshLoadingDecision(geom, source + " [" + candidate.label + "] from " + candidate.resourcePath);
        return ApplyUnityImporterLocalCorrection(importedObject, geom.name);
    }

    private Mesh LoadKnownGoodObjTextMesh(GeomEntry geom)
    {
        if (geom == null || string.IsNullOrWhiteSpace(geom.meshTextResourcePath))
        {
            return null;
        }

        return LoadObjTextMesh(geom.meshTextResourcePath, geom.mesh);
    }

    private static bool UnityImportedObjectMatchesObjTextMesh(
        Mesh expectedMesh,
        GameObject importedObject,
        out string rejectionReason)
    {
        rejectionReason = null;
        if (expectedMesh == null || importedObject == null)
        {
            return true;
        }

        Bounds importedBounds;
        if (!TryComputeLocalMeshBounds(importedObject.transform, out importedBounds))
        {
            rejectionReason = "no imported mesh bounds";
            return false;
        }

        Bounds expectedBounds = expectedMesh.bounds;
        float expectedMagnitude = Mathf.Max(expectedBounds.size.magnitude, 0.0001f);
        float centerError = (importedBounds.center - expectedBounds.center).magnitude / expectedMagnitude;
        float sizeError = (importedBounds.size - expectedBounds.size).magnitude / expectedMagnitude;

        if (centerError > 0.001f || sizeError > 0.001f)
        {
            rejectionReason = "bounds mismatch centerError="
                + centerError.ToString("0.####", CultureInfo.InvariantCulture)
                + " sizeError="
                + sizeError.ToString("0.####", CultureInfo.InvariantCulture);
            return false;
        }

        return true;
    }

    private static bool TryComputeLocalMeshBounds(Transform root, out Bounds bounds)
    {
        bounds = new Bounds();
        if (root == null)
        {
            return false;
        }

        MeshFilter[] filters = root.GetComponentsInChildren<MeshFilter>();
        bool hasBounds = false;
        Matrix4x4 rootFromWorld = root.worldToLocalMatrix;
        for (int i = 0; i < filters.Length; i++)
        {
            Mesh sharedMesh = filters[i] != null ? filters[i].sharedMesh : null;
            if (sharedMesh == null)
            {
                continue;
            }

            Bounds meshBounds = sharedMesh.bounds;
            Matrix4x4 rootFromMesh = rootFromWorld * filters[i].transform.localToWorldMatrix;
            EncapsulateTransformedBounds(ref bounds, meshBounds, rootFromMesh, ref hasBounds);
        }

        return hasBounds;
    }

    private static void EncapsulateTransformedBounds(
        ref Bounds aggregate,
        Bounds source,
        Matrix4x4 transform,
        ref bool hasBounds)
    {
        Vector3 center = source.center;
        Vector3 extents = source.extents;
        for (int x = -1; x <= 1; x += 2)
        {
            for (int y = -1; y <= 1; y += 2)
            {
                for (int z = -1; z <= 1; z += 2)
                {
                    Vector3 corner = center + Vector3.Scale(extents, new Vector3(x, y, z));
                    Vector3 transformed = transform.MultiplyPoint3x4(corner);
                    if (!hasBounds)
                    {
                        aggregate = new Bounds(transformed, Vector3.zero);
                        hasBounds = true;
                    }
                    else
                    {
                        aggregate.Encapsulate(transformed);
                    }
                }
            }
        }
    }

    private static void DestroyCreatedObject(GameObject target)
    {
        if (target == null)
        {
            return;
        }

        if (Application.isPlaying)
        {
            UnityEngine.Object.Destroy(target);
        }
        else
        {
            UnityEngine.Object.DestroyImmediate(target);
        }
    }

    private GameObject ApplyUnityImporterLocalCorrection(GameObject importedObject, string geomName)
    {
        bool hasRotationCorrection = unityImporterLocalEulerCorrection.sqrMagnitude > 0.0f;
        bool hasScaleCorrection = unityImporterLocalScaleCorrection != Vector3.one;
        if (!hasRotationCorrection && !hasScaleCorrection)
        {
            return importedObject;
        }

        GameObject wrapper = new GameObject(string.IsNullOrWhiteSpace(geomName) ? importedObject.name : geomName);
        importedObject.transform.SetParent(wrapper.transform, false);
        importedObject.transform.localPosition = Vector3.zero;
        importedObject.transform.localRotation = Quaternion.Euler(unityImporterLocalEulerCorrection);
        importedObject.transform.localScale = unityImporterLocalScaleCorrection;
        return wrapper;
    }

    private GameObject CreateObjTextMeshObject(GeomEntry geom)
    {
        Mesh mesh = LoadObjTextMesh(geom.meshTextResourcePath, geom.mesh);
        if (mesh == null)
        {
            return null;
        }

        GameObject meshObject = new GameObject(geom.name);
        MeshFilter filter = meshObject.AddComponent<MeshFilter>();
        MeshRenderer renderer = meshObject.AddComponent<MeshRenderer>();
        filter.sharedMesh = mesh;
        renderer.sharedMaterial = GetFallbackMaterial();
        LogMeshLoadingDecision(geom, "OBJ text debug mesh");
        return meshObject;
    }

    private void LogMeshLoadingDecision(GeomEntry geom, string source)
    {
        if (!logMeshLoadingDecisions)
        {
            return;
        }

        if (!string.IsNullOrWhiteSpace(meshLoadingLogNameFilter))
        {
            string geomName = geom != null ? geom.name : "";
            if (geomName == null
                || geomName.IndexOf(meshLoadingLogNameFilter, StringComparison.OrdinalIgnoreCase) < 0)
            {
                return;
            }
        }

        Debug.Log("MuJoCo geom '" + geom.name + "' loaded from " + source + ".");
    }

    private Mesh LoadObjTextMesh(string resourcePath, string meshName)
    {
        Mesh cachedMesh;
        if (meshObjTextCacheByPath.TryGetValue(resourcePath, out cachedMesh))
        {
            return cachedMesh;
        }

        TextAsset objText = Resources.Load<TextAsset>(resourcePath);
        if (objText == null)
        {
            Debug.LogWarning("Missing OBJ text resource at " + resourcePath + ". Falling back to Unity imported mesh.");
            return null;
        }

        Mesh mesh = BuildMeshFromObjText(objText.text, meshName);
        if (mesh == null)
        {
            Debug.LogWarning("Failed to parse OBJ text resource at " + resourcePath + ". Falling back to Unity imported mesh.");
            return null;
        }

        meshObjTextCacheByPath[resourcePath] = mesh;
        return mesh;
    }

    private static Mesh BuildMeshFromObjText(string objText, string meshName)
    {
        if (string.IsNullOrWhiteSpace(objText))
        {
            return null;
        }

        List<Vector3> vertices = new List<Vector3>();
        List<int> triangles = new List<int>();
        string[] lines = objText.Split('\n');

        for (int i = 0; i < lines.Length; i++)
        {
            string line = lines[i].Trim();
            if (line.Length == 0 || line[0] == '#')
            {
                continue;
            }

            string[] tokens = line.Split(ObjTokenSeparators, StringSplitOptions.RemoveEmptyEntries);
            if (tokens.Length == 0)
            {
                continue;
            }

            if (tokens[0] == "v" && tokens.Length >= 4)
            {
                float x;
                float y;
                float z;
                if (TryParseObjFloat(tokens[1], out x)
                    && TryParseObjFloat(tokens[2], out y)
                    && TryParseObjFloat(tokens[3], out z))
                {
                    vertices.Add(new Vector3(x, y, z));
                }
            }
            else if (tokens[0] == "f" && tokens.Length >= 4)
            {
                List<int> faceIndices = new List<int>();
                for (int tokenIndex = 1; tokenIndex < tokens.Length; tokenIndex++)
                {
                    int vertexIndex;
                    if (TryParseObjVertexIndex(tokens[tokenIndex], vertices.Count, out vertexIndex))
                    {
                        faceIndices.Add(vertexIndex);
                    }
                }

                for (int faceIndex = 1; faceIndex + 1 < faceIndices.Count; faceIndex++)
                {
                    triangles.Add(faceIndices[0]);
                    triangles.Add(faceIndices[faceIndex]);
                    triangles.Add(faceIndices[faceIndex + 1]);
                }
            }
        }

        if (vertices.Count == 0 || triangles.Count == 0)
        {
            return null;
        }

        Mesh mesh = new Mesh();
        mesh.name = string.IsNullOrWhiteSpace(meshName) ? "mujoco_obj_text_mesh" : meshName + "_obj_text";
        if (vertices.Count > 65535)
        {
            mesh.indexFormat = UnityEngine.Rendering.IndexFormat.UInt32;
        }

        mesh.vertices = vertices.ToArray();
        mesh.triangles = triangles.ToArray();
        mesh.RecalculateNormals();
        mesh.RecalculateBounds();
        return mesh;
    }

    private static bool TryParseObjFloat(string value, out float result)
    {
        return float.TryParse(value, NumberStyles.Float, CultureInfo.InvariantCulture, out result);
    }

    private static bool TryParseObjVertexIndex(string token, int vertexCount, out int index)
    {
        index = -1;
        if (string.IsNullOrWhiteSpace(token))
        {
            return false;
        }

        int slashIndex = token.IndexOf('/');
        string vertexToken = slashIndex >= 0 ? token.Substring(0, slashIndex) : token;

        int parsedIndex;
        if (!int.TryParse(vertexToken, NumberStyles.Integer, CultureInfo.InvariantCulture, out parsedIndex))
        {
            return false;
        }

        index = parsedIndex < 0 ? vertexCount + parsedIndex : parsedIndex - 1;
        return index >= 0 && index < vertexCount;
    }

    private Vector3 GetPrimitiveScale(GeomEntry geom)
    {
        string geomType = string.IsNullOrWhiteSpace(geom.type) ? "sphere" : geom.type.ToLowerInvariant();
        float[] size = geom.size;

        if (geomType == "mesh")
        {
            return Vector3.zero;
        }

        if (size == null || size.Length == 0)
        {
            return Vector3.one;
        }

        if (geomType == "box")
        {
            return new Vector3(2.0f * size[0], 2.0f * size[2], 2.0f * size[1]);
        }
        if (geomType == "sphere")
        {
            float radius = size[0];
            return new Vector3(2.0f * radius, 2.0f * radius, 2.0f * radius);
        }
        if (geomType == "cylinder")
        {
            float radius = size[0];
            float halfHeight = size.Length > 1 ? size[1] : radius;
            return new Vector3(2.0f * radius, halfHeight, 2.0f * radius);
        }
        if (geomType == "capsule")
        {
            float radius = size[0];
            float halfHeight = size.Length > 1 ? size[1] : radius;
            return new Vector3(2.0f * radius, halfHeight, 2.0f * radius);
        }
        if (geomType == "plane")
        {
            float halfX = size.Length > 0 ? size[0] : 1.0f;
            float halfY = size.Length > 1 ? size[1] : halfX;
            return new Vector3((2.0f * halfX) / 10.0f, 1.0f, (2.0f * halfY) / 10.0f);
        }

        return Vector3.one;
    }

    private void AssignMaterial(GameObject target, GeomEntry geom)
    {
        Material material = BuildMaterialForGeom(geom);
        Renderer[] renderers = target.GetComponentsInChildren<Renderer>();
        for (int i = 0; i < renderers.Length; i++)
        {
            renderers[i].sharedMaterial = material;
        }
    }

    private Material BuildMaterialForGeom(GeomEntry geom)
    {
        MaterialEntry materialEntry = FindMaterial(geom.material);
        string cacheKey = (geom.material ?? "geom")
            + "|" + FloatArrayKey(geom.rgba)
            + "|" + GetTextureScaleKey(geom, materialEntry);
        Material cached;
        if (materialCache.TryGetValue(cacheKey, out cached))
        {
            return cached;
        }

        Material material = new Material(FindLitShader());
        material.name = "mat_" + (string.IsNullOrWhiteSpace(geom.material) ? geom.name : geom.material);

        float[] rgba = geom.rgba != null && geom.rgba.Length >= 4
            ? geom.rgba
            : materialEntry != null ? materialEntry.rgba : null;
        Color color = rgba != null && rgba.Length >= 4
            ? new Color(rgba[0], rgba[1], rgba[2], rgba[3])
            : Color.white;
        SetMaterialColor(material, ConvertMujocoColorToUnity(color));
        ApplyMujocoMaterialProperties(material, materialEntry);

        if (materialEntry != null && !string.IsNullOrWhiteSpace(materialEntry.textureResourcePath))
        {
            Texture2D texture = Resources.Load<Texture2D>(materialEntry.textureResourcePath);
            if (texture != null)
            {
                SetMaterialTexture(material, texture, materialEntry, geom);
            }
        }

        materialCache[cacheKey] = material;
        return material;
    }

    private MaterialEntry FindMaterial(string materialName)
    {
        if (manifest == null || manifest.materials == null || string.IsNullOrWhiteSpace(materialName))
        {
            return null;
        }

        for (int i = 0; i < manifest.materials.Length; i++)
        {
            if (manifest.materials[i] != null && manifest.materials[i].name == materialName)
            {
                return manifest.materials[i];
            }
        }

        return null;
    }

    private Material GetFallbackMaterial()
    {
        if (fallbackMaterial != null)
        {
            return fallbackMaterial;
        }

        fallbackMaterial = new Material(FindLitShader());
        fallbackMaterial.name = "MujocoStaticFallback";
        SetMaterialColor(fallbackMaterial, Color.magenta);
        return fallbackMaterial;
    }

    private static Shader FindLitShader()
    {
        Shader shader = Shader.Find("Universal Render Pipeline/Lit");
        if (shader == null)
        {
            shader = Shader.Find("Standard");
        }
        if (shader == null)
        {
            shader = Shader.Find("Diffuse");
        }
        return shader;
    }

    private static void SetMaterialColor(Material material, Color color)
    {
        if (material.HasProperty("_BaseColor"))
        {
            material.SetColor("_BaseColor", color);
        }
        if (material.HasProperty("_Color"))
        {
            material.SetColor("_Color", color);
        }
    }

    private static Color ConvertMujocoColorToUnity(Color color)
    {
        if (QualitySettings.activeColorSpace == ColorSpace.Linear)
        {
            Color linear = color.linear;
            linear.a = color.a;
            return linear;
        }

        return color;
    }

    private static void ApplyMujocoMaterialProperties(Material material, MaterialEntry materialEntry)
    {
        if (materialEntry == null)
        {
            return;
        }

        float smoothness = Mathf.Clamp01(materialEntry.shininess);
        float metallic = Mathf.Clamp01(materialEntry.reflectance);
        float specular = Mathf.Clamp01(materialEntry.specular);

        SetMaterialFloat(material, "_Smoothness", smoothness);
        SetMaterialFloat(material, "_Glossiness", smoothness);
        SetMaterialFloat(material, "_Metallic", metallic);

        Color specularColor = ConvertMujocoColorToUnity(new Color(specular, specular, specular, 1.0f));
        if (material.HasProperty("_SpecColor"))
        {
            material.SetColor("_SpecColor", specularColor);
        }
    }

    private static void SetMaterialFloat(Material material, string propertyName, float value)
    {
        if (material.HasProperty(propertyName))
        {
            material.SetFloat(propertyName, value);
        }
    }

    private static void SetMaterialTexture(Material material, Texture2D texture, MaterialEntry materialEntry, GeomEntry geom)
    {
        texture.wrapMode = TextureWrapMode.Repeat;
        Vector2 textureScale = GetTextureScale(materialEntry, geom);

        if (material.HasProperty("_BaseMap"))
        {
            material.SetTexture("_BaseMap", texture);
            material.SetTextureScale("_BaseMap", textureScale);
        }
        if (material.HasProperty("_MainTex"))
        {
            material.SetTexture("_MainTex", texture);
            material.SetTextureScale("_MainTex", textureScale);
        }
    }

    private static Vector2 GetTextureScale(MaterialEntry materialEntry, GeomEntry geom)
    {
        if (materialEntry == null || materialEntry.texrepeat == null || materialEntry.texrepeat.Length == 0)
        {
            return Vector2.one;
        }

        float repeatU = materialEntry.texrepeat[0];
        float repeatV = materialEntry.texrepeat.Length > 1 ? materialEntry.texrepeat[1] : repeatU;
        Vector2 baseScale = new Vector2(repeatU, repeatV);
        if (!materialEntry.texuniform)
        {
            return baseScale;
        }

        Vector2 surfaceSize = GetTextureSurfaceSize(geom);
        return new Vector2(baseScale.x * surfaceSize.x, baseScale.y * surfaceSize.y);
    }

    private static string GetTextureScaleKey(GeomEntry geom, MaterialEntry materialEntry)
    {
        Vector2 textureScale = GetTextureScale(materialEntry, geom);
        return textureScale.x.ToString("R", CultureInfo.InvariantCulture)
            + ","
            + textureScale.y.ToString("R", CultureInfo.InvariantCulture);
    }

    private static Vector2 GetTextureSurfaceSize(GeomEntry geom)
    {
        if (geom == null || geom.size == null || geom.size.Length == 0)
        {
            return Vector2.one;
        }

        string geomType = string.IsNullOrWhiteSpace(geom.type) ? "" : geom.type.ToLowerInvariant();
        if (geomType == "plane")
        {
            float halfX = geom.size.Length > 0 ? geom.size[0] : 1.0f;
            float halfY = geom.size.Length > 1 ? geom.size[1] : halfX;
            return new Vector2(Mathf.Max(0.0001f, 2.0f * halfX), Mathf.Max(0.0001f, 2.0f * halfY));
        }

        if (geomType == "box")
        {
            float halfX = geom.size.Length > 0 ? geom.size[0] : 1.0f;
            float halfY = geom.size.Length > 1 ? geom.size[1] : halfX;
            return new Vector2(Mathf.Max(0.0001f, 2.0f * halfX), Mathf.Max(0.0001f, 2.0f * halfY));
        }

        return Vector2.one;
    }

    private static void RemoveColliders(GameObject target)
    {
        Collider[] colliders = target.GetComponentsInChildren<Collider>();
        for (int i = 0; i < colliders.Length; i++)
        {
            Destroy(colliders[i]);
        }
    }

    private static void ClearChildren(Transform root)
    {
        for (int i = root.childCount - 1; i >= 0; i--)
        {
            Destroy(root.GetChild(i).gameObject);
        }
    }

    private static string ReadString(Dictionary<string, object> source, string key)
    {
        object rawValue;
        if (!source.TryGetValue(key, out rawValue) || rawValue == null)
        {
            return null;
        }

        return rawValue as string;
    }

    private static int ReadInt(Dictionary<string, object> source, string key, int defaultValue)
    {
        object rawValue;
        if (!source.TryGetValue(key, out rawValue) || rawValue == null)
        {
            return defaultValue;
        }

        try
        {
            return Convert.ToInt32(rawValue, CultureInfo.InvariantCulture);
        }
        catch (Exception)
        {
            return defaultValue;
        }
    }

    private static bool TryReadObjectList(Dictionary<string, object> source, string key, out List<object> values)
    {
        values = null;

        object rawValue;
        if (!source.TryGetValue(key, out rawValue))
        {
            return false;
        }

        values = rawValue as List<object>;
        return values != null;
    }

    private static bool TryReadFloatArray(Dictionary<string, object> source, string key, out float[] values)
    {
        values = null;

        object rawValue;
        if (!source.TryGetValue(key, out rawValue))
        {
            return false;
        }

        List<object> rawList = rawValue as List<object>;
        if (rawList == null)
        {
            return false;
        }

        values = new float[rawList.Count];
        for (int i = 0; i < rawList.Count; i++)
        {
            values[i] = Convert.ToSingle(rawList[i], CultureInfo.InvariantCulture);
        }

        return true;
    }

    private static bool TryReadFloatArray(Dictionary<string, object> source, string key, int expectedCount, out float[] values)
    {
        values = null;

        object rawValue;
        if (!source.TryGetValue(key, out rawValue))
        {
            return false;
        }

        List<object> rawList = rawValue as List<object>;
        if (rawList == null || rawList.Count < expectedCount)
        {
            return false;
        }

        values = new float[expectedCount];
        for (int i = 0; i < expectedCount; i++)
        {
            values[i] = Convert.ToSingle(rawList[i], CultureInfo.InvariantCulture);
        }

        return true;
    }

    private static Vector3 ConvertMjPosition(float[] mjPosition, bool local = false)
    {
        if (mjPosition == null || mjPosition.Length < 3)
        {
            return Vector3.zero;
        }

        return new Vector3(mjPosition[0], mjPosition[2], mjPosition[1]);
    }

    private static Quaternion ConvertMjMatrixRowMajor(float[] matrix)
    {
        if (matrix == null || matrix.Length < 9)
        {
            return Quaternion.identity;
        }

        int[] map = { 0, 2, 1 };
        Matrix4x4 unity = Matrix4x4.identity;
        for (int row = 0; row < 3; row++)
        {
            for (int col = 0; col < 3; col++)
            {
                unity[row, col] = matrix[map[row] * 3 + map[col]];
            }
        }

        return QuaternionFromMatrix(unity);
    }

    private static Quaternion ConvertMjQuaternionWxyz(float[] q)
    {
        if (q == null || q.Length < 4)
        {
            return Quaternion.identity;
        }

        float w = q[0];
        float x = q[1];
        float y = q[2];
        float z = q[3];
        float norm = Mathf.Sqrt(w * w + x * x + y * y + z * z);
        if (norm <= 0.0f)
        {
            return Quaternion.identity;
        }

        w /= norm;
        x /= norm;
        y /= norm;
        z /= norm;

        float[,] mj = new float[3, 3];
        mj[0, 0] = 1.0f - 2.0f * (y * y + z * z);
        mj[0, 1] = 2.0f * (x * y - z * w);
        mj[0, 2] = 2.0f * (x * z + y * w);
        mj[1, 0] = 2.0f * (x * y + z * w);
        mj[1, 1] = 1.0f - 2.0f * (x * x + z * z);
        mj[1, 2] = 2.0f * (y * z - x * w);
        mj[2, 0] = 2.0f * (x * z - y * w);
        mj[2, 1] = 2.0f * (y * z + x * w);
        mj[2, 2] = 1.0f - 2.0f * (x * x + y * y);

        int[] map = { 0, 2, 1 };
        Matrix4x4 unity = Matrix4x4.identity;
        for (int row = 0; row < 3; row++)
        {
            for (int col = 0; col < 3; col++)
            {
                unity[row, col] = mj[map[row], map[col]];
            }
        }

        return QuaternionFromMatrix(unity);
    }

    private static Quaternion QuaternionFromMatrix(Matrix4x4 m)
    {
        float trace = m.m00 + m.m11 + m.m22;
        Quaternion q = new Quaternion();

        if (trace > 0.0f)
        {
            float s = Mathf.Sqrt(trace + 1.0f) * 2.0f;
            q.w = 0.25f * s;
            q.x = (m.m21 - m.m12) / s;
            q.y = (m.m02 - m.m20) / s;
            q.z = (m.m10 - m.m01) / s;
        }
        else if (m.m00 > m.m11 && m.m00 > m.m22)
        {
            float s = Mathf.Sqrt(1.0f + m.m00 - m.m11 - m.m22) * 2.0f;
            q.w = (m.m21 - m.m12) / s;
            q.x = 0.25f * s;
            q.y = (m.m01 + m.m10) / s;
            q.z = (m.m02 + m.m20) / s;
        }
        else if (m.m11 > m.m22)
        {
            float s = Mathf.Sqrt(1.0f + m.m11 - m.m00 - m.m22) * 2.0f;
            q.w = (m.m02 - m.m20) / s;
            q.x = (m.m01 + m.m10) / s;
            q.y = 0.25f * s;
            q.z = (m.m12 + m.m21) / s;
        }
        else
        {
            float s = Mathf.Sqrt(1.0f + m.m22 - m.m00 - m.m11) * 2.0f;
            q.w = (m.m10 - m.m01) / s;
            q.x = (m.m02 + m.m20) / s;
            q.y = (m.m12 + m.m21) / s;
            q.z = 0.25f * s;
        }

        return q.normalized;
    }

    private static string FloatArrayKey(float[] values)
    {
        if (values == null || values.Length == 0)
        {
            return "";
        }

        StringBuilder builder = new StringBuilder();
        for (int i = 0; i < values.Length; i++)
        {
            if (i > 0)
            {
                builder.Append(",");
            }
            builder.Append(values[i].ToString("R", CultureInfo.InvariantCulture));
        }
        return builder.ToString();
    }

    private static bool IsMissingFloatArray(float[] values)
    {
        return values == null || values.Length == 0;
    }

    [Serializable]
    public class SceneManifest
    {
        public string schema;
        public string sourceXml;
        public string resourcePrefix;
        public string coordinateConversion;
        public string meshExportSource;
        public MeshAsset[] meshes;
        public TextureAsset[] textures;
        public MaterialEntry[] materials;
        public GeomEntry[] geoms;
        public MissingAsset[] missingAssets;
    }

    [Serializable]
    public class MeshAsset
    {
        public string name;
        public string source;
        public string resourcePath;
        public string importerResourcePath;
        public string mujocoAxesNoBakeResourcePath;
        public string unityAxesWithUnityBakeResourcePath;
        public string unityAxesPreMirrorXNoBakeResourcePath;
        public string textResourcePath;
        public string exportSource;
        public float[] scale;
    }

    [Serializable]
    public class TextureAsset
    {
        public string name;
        public string source;
        public string resourcePath;
        public string type;
        public string builtin;
        public float[] rgb1;
        public float[] rgb2;
    }

    [Serializable]
    public class MaterialEntry
    {
        public string name;
        public float[] rgba;
        public string texture;
        public string textureResourcePath;
        public float[] texrepeat;
        public bool texuniform;
        public float specular;
        public float shininess;
        public float reflectance;
    }

    [Serializable]
    public class GeomEntry
    {
        public string name;
        public string bodyName;
        public string type;
        public int group;
        public string mesh;
        public string meshResourcePath;
        public string meshImporterResourcePath;
        public string meshMujocoAxesNoBakeResourcePath;
        public string meshUnityAxesWithUnityBakeResourcePath;
        public string meshUnityAxesPreMirrorXNoBakeResourcePath;
        public string meshTextResourcePath;
        public string material;
        public float[] rgba;
        public float[] pos;
        public float[] quat_wxyz;
        public int geom_id;
        public float[] compiled_pos;
        public float[] compiled_quat_wxyz;
        public float[] compiled_size;
        public float[] world_rot_matrix_rowmajor;
        public float[] size;
    }

    [Serializable]
    public class MissingAsset
    {
        public string kind;
        public string name;
        public string path;
    }

    private static class MiniJson
    {
        public static object Deserialize(string json)
        {
            if (json == null)
            {
                return null;
            }
            return new Parser(json).ParseValue();
        }

        private class Parser
        {
            private readonly string json;
            private int index;

            public Parser(string json)
            {
                this.json = json;
                index = 0;
            }

            public object ParseValue()
            {
                SkipWhitespace();
                if (index >= json.Length)
                {
                    return null;
                }

                char c = json[index];
                if (c == '{')
                {
                    return ParseObject();
                }
                if (c == '[')
                {
                    return ParseArray();
                }
                if (c == '"')
                {
                    return ParseString();
                }
                if (c == 't')
                {
                    ConsumeLiteral("true");
                    return true;
                }
                if (c == 'f')
                {
                    ConsumeLiteral("false");
                    return false;
                }
                if (c == 'n')
                {
                    ConsumeLiteral("null");
                    return null;
                }

                return ParseNumber();
            }

            private Dictionary<string, object> ParseObject()
            {
                Dictionary<string, object> result = new Dictionary<string, object>();
                index++;

                while (true)
                {
                    SkipWhitespace();
                    if (index >= json.Length)
                    {
                        return result;
                    }
                    if (json[index] == '}')
                    {
                        index++;
                        return result;
                    }

                    string key = ParseString();
                    SkipWhitespace();
                    if (index < json.Length && json[index] == ':')
                    {
                        index++;
                    }

                    object value = ParseValue();
                    result[key] = value;

                    SkipWhitespace();
                    if (index < json.Length && json[index] == ',')
                    {
                        index++;
                    }
                }
            }

            private List<object> ParseArray()
            {
                List<object> result = new List<object>();
                index++;

                while (true)
                {
                    SkipWhitespace();
                    if (index >= json.Length)
                    {
                        return result;
                    }
                    if (json[index] == ']')
                    {
                        index++;
                        return result;
                    }

                    result.Add(ParseValue());
                    SkipWhitespace();
                    if (index < json.Length && json[index] == ',')
                    {
                        index++;
                    }
                }
            }

            private string ParseString()
            {
                StringBuilder builder = new StringBuilder();
                if (index < json.Length && json[index] == '"')
                {
                    index++;
                }

                while (index < json.Length)
                {
                    char c = json[index++];
                    if (c == '"')
                    {
                        break;
                    }
                    if (c == '\\' && index < json.Length)
                    {
                        char escaped = json[index++];
                        if (escaped == '"' || escaped == '\\' || escaped == '/')
                        {
                            builder.Append(escaped);
                        }
                        else if (escaped == 'b')
                        {
                            builder.Append('\b');
                        }
                        else if (escaped == 'f')
                        {
                            builder.Append('\f');
                        }
                        else if (escaped == 'n')
                        {
                            builder.Append('\n');
                        }
                        else if (escaped == 'r')
                        {
                            builder.Append('\r');
                        }
                        else if (escaped == 't')
                        {
                            builder.Append('\t');
                        }
                        else if (escaped == 'u' && index + 4 <= json.Length)
                        {
                            string hex = json.Substring(index, 4);
                            builder.Append((char)int.Parse(hex, NumberStyles.HexNumber, CultureInfo.InvariantCulture));
                            index += 4;
                        }
                    }
                    else
                    {
                        builder.Append(c);
                    }
                }

                return builder.ToString();
            }

            private object ParseNumber()
            {
                int start = index;
                while (index < json.Length)
                {
                    char c = json[index];
                    if ((c >= '0' && c <= '9') || c == '-' || c == '+' || c == '.' || c == 'e' || c == 'E')
                    {
                        index++;
                    }
                    else
                    {
                        break;
                    }
                }

                string number = json.Substring(start, index - start);
                double value;
                if (double.TryParse(number, NumberStyles.Float, CultureInfo.InvariantCulture, out value))
                {
                    return value;
                }

                return 0.0;
            }

            private void ConsumeLiteral(string literal)
            {
                if (index + literal.Length <= json.Length)
                {
                    index += literal.Length;
                }
            }

            private void SkipWhitespace()
            {
                while (index < json.Length && char.IsWhiteSpace(json[index]))
                {
                    index++;
                }
            }
        }
    }
}
