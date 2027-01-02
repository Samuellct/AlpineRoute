// fichier genere par scripts/gen-api.mjs, ne pas modifier
export interface paths {
    "/admin/cache-stats": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Api Cache Stats */
        get: operations["api_cache_stats_admin_cache_stats_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/admin/invalidate-cache": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Api Invalidate Cache */
        post: operations["api_invalidate_cache_admin_invalidate_cache_post"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/admin/reload-index": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Api Reload Index */
        post: operations["api_reload_index_admin_reload_index_post"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/health": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Health */
        get: operations["health_health_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/v1/alpine-routes": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Api List Alpine Routes */
        get: operations["api_list_alpine_routes_v1_alpine_routes_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/v1/alpine-routes/geojson": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Api Alpine Routes Geojson */
        get: operations["api_alpine_routes_geojson_v1_alpine_routes_geojson_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/v1/alpine-routes/summits": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Api List Summits */
        get: operations["api_list_summits_v1_alpine_routes_summits_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/v1/alpine-routes/{route_id}": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Api Get Alpine Route */
        get: operations["api_get_alpine_route_v1_alpine_routes__route_id__get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/v1/alpine-routes/{route_id}/gpx": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Api Alpine Route Gpx */
        get: operations["api_alpine_route_gpx_v1_alpine_routes__route_id__gpx_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/v1/calculate": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Calculate */
        post: operations["calculate_v1_calculate_post"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/v1/evaluate": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /**
         * Api Evaluate
         * @description Tronçons, motifs hors profil et avertissements d'une ligne fournie. Sa géométrie n'est pas recalculée.
         */
        post: operations["api_evaluate_v1_evaluate_post"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/v1/export/gpx": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /**
         * Api Export Gpx
         * @description GPX d'un itinéraire reçu du serveur, enregistré ou non, même si le calcul a expiré.
         */
        post: operations["api_export_gpx_v1_export_gpx_post"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/v1/geocode": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Api Geocode */
        get: operations["api_geocode_v1_geocode_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/v1/glaciers": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * Api Glaciers
         * @description Retourne les contours glaciaires dans la bbox en GeoJSON.
         */
        get: operations["api_glaciers_v1_glaciers_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/v1/jobs": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Calculate Async */
        post: operations["calculate_async_v1_jobs_post"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/v1/jobs/{job_id}": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Api Job */
        get: operations["api_job_v1_jobs__job_id__get"];
        put?: never;
        post?: never;
        /**
         * Api Cancel Job
         * @description Annule. Un calcul en attente rend sa place tout de suite, un calcul en cours à son prochain point d'arrêt.
         */
        delete: operations["api_cancel_job_v1_jobs__job_id__delete"];
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/v1/jobs/{job_id}/events": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * Api Job Events
         * @description Chaque message porte tout l'état : après une coupure, le premier reçu suffit. `Last-Event-ID` évite de relire le dernier.
         */
        get: operations["api_job_events_v1_jobs__job_id__events_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/v1/jobs/{job_id}/layers/{kind}": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Api Job Layer */
        get: operations["api_job_layer_v1_jobs__job_id__layers__kind__get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/v1/library/geojson": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Api Library Geojson */
        get: operations["api_library_geojson_v1_library_geojson_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/v1/map": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * Api Map
         * @description Fond et relief préparés avec l'édition. Un fichier absent n'est pas cité.
         */
        get: operations["api_map_v1_map_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/v1/map/{name}.pmtiles": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Api Map File */
        get: operations["api_map_file_v1_map__name__pmtiles_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/v1/routes": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Api List Routes */
        get: operations["api_list_routes_v1_routes_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/v1/routes/{route_id}": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Api Get Route */
        get: operations["api_get_route_v1_routes__route_id__get"];
        put?: never;
        post?: never;
        /** Api Delete Route */
        delete: operations["api_delete_route_v1_routes__route_id__delete"];
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/v1/routes/{route_id}/gpx": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Api Route Gpx */
        get: operations["api_route_gpx_v1_routes__route_id__gpx_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/v1/terrain-segments": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Api List Terrain Segments */
        get: operations["api_list_terrain_segments_v1_terrain_segments_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/v1/terrain-segments/geojson": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Api Terrain Segments Geojson */
        get: operations["api_terrain_segments_geojson_v1_terrain_segments_geojson_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/v1/zones": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Api List Zones */
        get: operations["api_list_zones_v1_zones_get"];
        put?: never;
        /** Api Create Zone */
        post: operations["api_create_zone_v1_zones_post"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/v1/zones/{zone_id}": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Api Get Zone */
        get: operations["api_get_zone_v1_zones__zone_id__get"];
        /** Api Update Zone */
        put: operations["api_update_zone_v1_zones__zone_id__put"];
        post?: never;
        /** Api Delete Zone */
        delete: operations["api_delete_zone_v1_zones__zone_id__delete"];
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
}
export type webhooks = Record<string, never>;
export interface components {
    schemas: {
        /** AlpineRoute */
        AlpineRoute: {
            /** Created At */
            created_at: string;
            /** Distance M */
            distance_m: number | null;
            /** Dplus M */
            dplus_m: number | null;
            /** End Lat */
            end_lat: number | null;
            /** End Lon */
            end_lon: number | null;
            /**
             * Gpx Path
             * @description Nom de la trace dans la bibliothèque
             */
            gpx_path: string;
            /** Grade */
            grade: string | null;
            /** Grade Ord */
            grade_ord: number | null;
            /** Id */
            id: number;
            /** Massif */
            massif: string | null;
            /** Notes */
            notes: string | null;
            /** Start Lat */
            start_lat: number | null;
            /** Start Lon */
            start_lon: number | null;
            /** Summit */
            summit: string | null;
            /** Voie */
            voie: string | null;
        };
        /** AlpineRouteDetail */
        AlpineRouteDetail: {
            /** Created At */
            created_at: string;
            /** Distance M */
            distance_m: number | null;
            /** Dplus M */
            dplus_m: number | null;
            /** End Lat */
            end_lat: number | null;
            /** End Lon */
            end_lon: number | null;
            /** Geojson */
            geojson: {
                [key: string]: unknown;
            } | null;
            /**
             * Gpx Path
             * @description Nom de la trace dans la bibliothèque
             */
            gpx_path: string;
            /** Grade */
            grade: string | null;
            /** Grade Ord */
            grade_ord: number | null;
            /** Id */
            id: number;
            /** Massif */
            massif: string | null;
            /** Notes */
            notes: string | null;
            /** Start Lat */
            start_lat: number | null;
            /** Start Lon */
            start_lon: number | null;
            /** Summit */
            summit: string | null;
            /** Voie */
            voie: string | null;
        };
        /** AlpineRouteList */
        AlpineRouteList: {
            /** Count */
            count: number;
            /** Routes */
            routes: components["schemas"]["AlpineRoute"][];
        };
        /** CacheCleared */
        CacheCleared: {
            /** Invalidated */
            invalidated: number;
            /**
             * Status
             * @constant
             */
            status: "ok";
        };
        /** CacheStats */
        CacheStats: Record<string, never>;
        /** Daylight */
        Daylight: {
            /** Month */
            month: number;
            /** Sunrise H */
            sunrise_h: number;
            /** Sunset H */
            sunset_h: number;
        };
        /** Decision */
        Decision: {
            /** Branch */
            branch: string | null;
            /** Fallbacks */
            fallbacks: components["schemas"]["Fallback"][];
            /** Reason */
            reason: string;
        };
        /** Done */
        Done: {
            /** Id */
            id: number;
            /**
             * Status
             * @enum {string}
             */
            status: "created" | "updated" | "deleted";
        };
        /** Duration */
        Duration: {
            /**
             * Activity
             * @enum {string}
             */
            activity: "hiking" | "alpinism";
            /** Moving H */
            moving_h: number;
            /** P25 H */
            p25_h: number;
            /** P50 H */
            p50_h: number;
            /** P75 H */
            p75_h: number;
            /** P90 H */
            p90_h: number;
        };
        /** Error */
        Error: {
            /**
             * Code
             * @description Code stable, à tester côté client
             */
            code: string;
            /**
             * Detail
             * @description Phrase à montrer
             */
            detail: string;
        };
        /** Evaluation */
        Evaluation: {
            /** Degraded Layers */
            degraded_layers: string[];
            /**
             * Routes
             * @description Une par segment du GPX, géométrie inchangée
             */
            routes: components["schemas"]["RouteFeature"][];
            validity: components["schemas"]["Validity"];
        };
        /** Fallback */
        Fallback: {
            /** From */
            from?: string | null;
            /** Reason */
            reason: string;
            /** To */
            to: string;
        };
        /** FeatureCollection */
        FeatureCollection: {
            /** Features */
            features: {
                [key: string]: unknown;
            }[];
            /**
             * Type
             * @constant
             */
            type: "FeatureCollection";
        };
        /** GpxRequest */
        GpxRequest: {
            /** Name */
            name: string;
            /** @description Itinéraire tel que reçu dans un résultat */
            route: components["schemas"]["RouteFeature"];
            /**
             * Stale
             * @description Les réglages ont changé depuis le calcul
             * @default false
             */
            stale?: boolean;
            /**
             * Warnings
             * @description Avertissements du calcul entier
             * @default []
             */
            warnings?: components["schemas"]["Warning"][];
        };
        /** GradedPart */
        GradedPart: {
            /** From Km */
            from_km: number;
            /**
             * Sac Scale
             * @description 1 à 6 = T1 à T6, 0 = sans cotation
             */
            sac_scale: number;
            /** To Km */
            to_km: number;
            /**
             * Ungraded
             * @default false
             */
            ungraded?: boolean;
        };
        /** Health */
        Health: {
            /**
             * Status
             * @constant
             */
            status: "ok";
        };
        /** HikerProfile */
        HikerProfile: {
            /**
             * Activity
             * @default hiking
             * @enum {string}
             */
            activity?: "hiking" | "alpinism";
            /**
             * Avoid Glacier
             * @description Faux : le glacier ne coûte pas plus cher. En alpinisme avec glacier accepté seulement
             * @default true
             */
            avoid_glacier?: boolean;
            /**
             * Climbing
             * @default false
             */
            climbing?: boolean;
            /**
             * Glacier
             * @default false
             */
            glacier?: boolean;
            /**
             * Max Grade
             * @default 2
             */
            max_grade?: number;
            /**
             * Max Slope Deg
             * @description Pente libre hors sentier, 20 à 45° en randonnée, 30 à 60° en alpinisme
             */
            max_slope_deg?: number | null;
            /**
             * Max Step M
             * @description Hauteur des ressauts plus raides, si le profil en admet
             */
            max_step_m?: number | null;
            /**
             * Pace
             * @description Allure, 1 = celle du modèle. Change les durées, pas le tracé
             * @default 1
             */
            pace?: number;
            /**
             * Stay On Trails
             * @description Un chemin connu dans le profil passe toujours devant le hors sentier
             * @default false
             */
            stay_on_trails?: boolean;
        };
        /** IndexReloaded */
        IndexReloaded: {
            /**
             * Status
             * @constant
             */
            status: "ok";
        };
        /** JobCreated */
        JobCreated: {
            /** Job Id */
            job_id: string;
        };
        /**
         * JobState
         * @description État d'un calcul, et message du flux : le même objet.
         */
        JobState: {
            /**
             * Code
             * @description Code d'erreur si status = error
             */
            code?: string | null;
            /** Message */
            message: string;
            /** Progress */
            progress: number;
            /** @description Si status = completed */
            result?: components["schemas"]["RouteResult"] | null;
            /**
             * Seq
             * @description Numéro du message, aussi l'id de l'événement
             */
            seq: number;
            /**
             * Status
             * @enum {string}
             */
            status: "queued" | "running" | "completed" | "error" | "cancelled";
            /** Step */
            step: string;
        };
        /** Line */
        Line: {
            /** Coordinates */
            coordinates: (number | null)[][];
            /**
             * Type
             * @default LineString
             * @constant
             */
            type?: "LineString";
        };
        /**
         * LineRequest
         * @description Une ligne à relire sans la recalculer : gpx (contenu du fichier) ou line, l'un des deux.
         */
        LineRequest: {
            /**
             * Acclimatized
             * @default true
             */
            acclimatized?: boolean;
            /**
             * Conditions
             * @description État du terrain dit par le marcheur : neige signalée plus bas (snowy) ou seulement sur glacier (dry). Sans effet sur le tracé
             * @default unknown
             * @enum {string}
             */
            conditions?: "unknown" | "dry" | "snowy";
            /**
             * Date
             * @description Jour de la sortie, dans le mois demandé : ajoute la neige vue par satellite, si une image a 15 jours au plus
             */
            date?: string | null;
            /** Gpx */
            gpx?: string | null;
            line?: components["schemas"]["Line"] | null;
            /**
             * Month
             * @default 7
             */
            month?: number;
            /**
             * Observed
             * @description Date du relevé de line, si elle est connue
             */
            observed?: string | null;
            /**
             * @default {
             *       "activity": "hiking",
             *       "avoid_glacier": true,
             *       "climbing": false,
             *       "glacier": false,
             *       "max_grade": 2,
             *       "pace": 1,
             *       "stay_on_trails": false
             *     }
             */
            profile?: components["schemas"]["HikerProfile"];
        };
        /** LineString */
        LineString: {
            /** Coordinates */
            coordinates: (number | null)[][];
            /**
             * Type
             * @constant
             */
            type: "LineString";
        };
        /** MapFile */
        MapFile: {
            /**
             * Bounds
             * @description ouest, sud, est, nord
             */
            bounds: number[];
            /** Bytes */
            bytes: number;
            /**
             * Date
             * @description Date des données
             */
            date: string;
            /**
             * Fine Bounds
             * @description Là où le fichier a sa pleine finesse : Lidar à 1 m, courbes de niveau
             */
            fine_bounds: number[];
            /** Licence */
            licence: string;
            /** Sources */
            sources: {
                [key: string]: string;
            };
            /**
             * Url
             * @description Archive PMTiles, à lire par morceaux (Range)
             */
            url: string;
        };
        /** MapFiles */
        MapFiles: {
            /** @description Fond vectoriel tiré de l'extrait OSM du calcul */
            basemap?: components["schemas"]["MapFile"] | null;
            /** @description Relief raster-dem, codage mapbox, tuiles de 512 px */
            relief?: components["schemas"]["MapFile"] | null;
        };
        /** Outlines */
        Outlines: {
            /** Dates */
            dates: string[];
            /** Source */
            source: string;
        };
        /** Place */
        Place: {
            /** Display Name */
            display_name: string;
            /** Lat */
            lat: string;
            /** Lon */
            lon: string;
        };
        /** PlaceList */
        PlaceList: {
            /** Results */
            results: components["schemas"]["Place"][];
        };
        /** ProfileReason */
        ProfileReason: {
            /** Km */
            km: number;
            /**
             * Reason
             * @enum {string}
             */
            reason: "grade" | "via_ferrata" | "glacier" | "slope" | "zone" | "unverified_slope" | "protected" | "drawn";
        };
        /** ProtectedArea */
        ProtectedArea: {
            /** Act */
            act: string;
            /** Date */
            date: string;
            /** Forbidden */
            forbidden: boolean;
            /** Km */
            km: number;
            /** Name */
            name: string;
            /** Rule */
            rule: string;
            /** Url */
            url: string;
        };
        /** Relief */
        Relief: {
            /** Dates */
            dates: string[];
            /** Fallback */
            fallback: string | null;
            /** Resolution M */
            resolution_m: number | null;
            /** Source */
            source: string | null;
        };
        /** RouteDetail */
        RouteDetail: {
            /** Acclimatized */
            acclimatized: number;
            /** Computation Time S */
            computation_time_s: number | null;
            /** Cost Total */
            cost_total: number | null;
            /** Created At */
            created_at: string;
            /** Dem Resolution */
            dem_resolution: number;
            /** Dem Source */
            dem_source: string;
            /** Distance M */
            distance_m: number | null;
            /** Dminus M */
            dminus_m: number | null;
            /** Dplus M */
            dplus_m: number | null;
            /** End Lat */
            end_lat: number;
            /** End Lon */
            end_lon: number;
            geojson: components["schemas"]["RouteFeature"] | null;
            /** Glacier Pct */
            glacier_pct: number | null;
            /** Id */
            id: number;
            /** Name */
            name: string | null;
            /** Season Month */
            season_month: number;
            /** Start Lat */
            start_lat: number;
            /** Start Lon */
            start_lon: number;
            /** Warnings */
            warnings: components["schemas"]["Warning"][];
        };
        /** RouteFeature */
        RouteFeature: {
            geometry: components["schemas"]["LineString"];
            properties: components["schemas"]["RouteProperties"];
            /**
             * Type
             * @constant
             */
            type: "Feature";
        };
        /** RouteList */
        RouteList: {
            /** Count */
            count: number;
            /** Routes */
            routes: components["schemas"]["RouteSummary"][];
        };
        /** RouteProperties */
        RouteProperties: {
            /**
             * Avalanche Bulletin
             * @description Page du bulletin d'avalanche, de novembre à mai sur terrain enneigé. Son niveau n'est pas repris
             */
            avalanche_bulletin?: string | null;
            /** Coarse Km */
            coarse_km?: number | null;
            /** Cost Total */
            cost_total?: number | null;
            daylight?: components["schemas"]["Daylight"] | null;
            /** Distance Km */
            distance_km: number;
            /** Dminus M */
            dminus_m: number;
            /** Dplus M */
            dplus_m: number;
            /** Drawn Km */
            drawn_km?: number | null;
            /**
             * Drawn Spans
             * @default []
             */
            drawn_spans?: number[][];
            duration?: components["schemas"]["Duration"] | null;
            /** Elevation Source */
            elevation_source?: string | null;
            /** Flat Km */
            flat_km?: number | null;
            /** Glacier Km */
            glacier_km?: number | null;
            /**
             * Glacier Pct
             * @description null : contours indisponibles
             */
            glacier_pct?: number | null;
            /** Glacier Years */
            glacier_years?: number[] | null;
            /**
             * Gpx Sources
             * @default []
             */
            gpx_sources?: string[];
            /** N Bridges */
            n_bridges?: number | null;
            /** N Points */
            n_points: number;
            /**
             * Out Of Profile
             * @default []
             */
            out_of_profile?: components["schemas"]["ProfileReason"][];
            /**
             * Protected Areas
             * @default []
             */
            protected_areas?: components["schemas"]["ProtectedArea"][];
            /**
             * Protected Unknown Km
             * @description Longueur hors du périmètre des espaces protégés connus
             */
            protected_unknown_km?: number | null;
            /**
             * Rank
             * @description Place dans la liste, 1 = premier. Ne dit rien du terrain
             */
            rank: number;
            /** Resolution M */
            resolution_m?: number | null;
            /**
             * Sac Scale Segments
             * @default []
             */
            sac_scale_segments?: components["schemas"]["GradedPart"][];
            /**
             * Segments
             * @description Tronçons typés, du départ à l'arrivée ; absents des itinéraires d'avant la 2.14
             * @default []
             */
            segments?: components["schemas"]["Segment"][];
            /** @description Absent sans date de sortie */
            snow_image?: components["schemas"]["SnowImage"] | null;
            /**
             * Steep Passages
             * @default []
             */
            steep_passages?: components["schemas"]["SteepPassage"][];
            /** Strategy */
            strategy?: string | null;
            sun?: components["schemas"]["Sun"] | null;
            /** @description Hors sentier au-delà de la pente du profil */
            too_steep?: components["schemas"]["TooSteep"] | null;
            /**
             * Trails Unknown
             * @description Couche des sentiers absente : durée comptée hors sentier
             */
            trails_unknown?: boolean | null;
            /** Transition Point */
            transition_point?: number[] | null;
            /**
             * Transition Points
             * @default []
             */
            transition_points?: number[][];
            /** Ungraded Km */
            ungraded_km?: number | null;
            /** Unverified Km */
            unverified_km?: number | null;
            validity?: components["schemas"]["Validity"] | null;
            /** Variant Name */
            variant_name?: string | null;
            /**
             * Warnings
             * @default []
             */
            warnings?: components["schemas"]["Warning"][];
        };
        /** RouteRequest */
        RouteRequest: {
            /**
             * Acclimatized
             * @default true
             */
            acclimatized?: boolean;
            /**
             * Conditions
             * @description État du terrain dit par le marcheur : neige signalée plus bas (snowy) ou seulement sur glacier (dry). Sans effet sur le tracé
             * @default unknown
             * @enum {string}
             */
            conditions?: "unknown" | "dry" | "snowy";
            /**
             * Date
             * @description Jour de la sortie, dans le mois demandé : ajoute la neige vue par satellite, si une image a 15 jours au plus
             */
            date?: string | null;
            /** End Lat */
            end_lat: number;
            /** End Lon */
            end_lon: number;
            /**
             * Month
             * @default 7
             */
            month?: number;
            /**
             * N Alternatives
             * @default 2
             */
            n_alternatives?: number;
            /** Name */
            name?: string | null;
            /**
             * @default {
             *       "activity": "hiking",
             *       "avoid_glacier": true,
             *       "climbing": false,
             *       "glacier": false,
             *       "max_grade": 2,
             *       "pace": 1,
             *       "stay_on_trails": false
             *     }
             */
            profile?: components["schemas"]["HikerProfile"];
            /** Resolution */
            resolution?: number | null;
            /**
             * Save
             * @default true
             */
            save?: boolean;
            /** Start Lat */
            start_lat: number;
            /** Start Lon */
            start_lon: number;
        };
        /** RouteResult */
        RouteResult: {
            /** Computation Time S */
            computation_time_s: number;
            /** Coverage */
            coverage?: string | null;
            decision: components["schemas"]["Decision"];
            /**
             * Degraded Layers
             * @default []
             */
            degraded_layers?: string[];
            /** Dem Resolution M */
            dem_resolution_m?: number | null;
            /**
             * Dem Source
             * @description Absent d'un itinéraire tout en réseau
             */
            dem_source?: string | null;
            /**
             * Dev Layers
             * @default []
             */
            dev_layers?: string[];
            /** Job Id */
            job_id?: string | null;
            /**
             * Layers Used
             * @default []
             */
            layers_used?: string[];
            /** N Routes */
            n_routes?: number | null;
            /** @description Premier choix ; null si rien ne tient dans le profil */
            route: components["schemas"]["RouteFeature"] | null;
            /**
             * Routes
             * @description Tous les itinéraires, quand il y en a plusieurs ou aucun dans le profil
             * @default []
             */
            routes?: components["schemas"]["RouteFeature"][];
            /** Saved Route Id */
            saved_route_id?: number | null;
            /** Snap End M */
            snap_end_m?: number | null;
            /** Snap Start M */
            snap_start_m?: number | null;
            /**
             * Status
             * @enum {string}
             */
            status: "ok" | "out_of_profile";
            /** Strategy */
            strategy: string;
            /** Valhalla Available */
            valhalla_available?: boolean | null;
            validity: components["schemas"]["Validity"];
            /**
             * Warnings
             * @default []
             */
            warnings?: components["schemas"]["Warning"][];
        };
        /** RouteSummary */
        RouteSummary: {
            /** Acclimatized */
            acclimatized: number;
            /** Computation Time S */
            computation_time_s: number | null;
            /** Cost Total */
            cost_total: number | null;
            /** Created At */
            created_at: string;
            /** Dem Resolution */
            dem_resolution: number;
            /** Dem Source */
            dem_source: string;
            /** Distance M */
            distance_m: number | null;
            /** Dminus M */
            dminus_m: number | null;
            /** Dplus M */
            dplus_m: number | null;
            /** End Lat */
            end_lat: number;
            /** End Lon */
            end_lon: number;
            /** Glacier Pct */
            glacier_pct: number | null;
            /** Id */
            id: number;
            /** Name */
            name: string | null;
            /** Season Month */
            season_month: number;
            /** Start Lat */
            start_lat: number;
            /** Start Lon */
            start_lon: number;
        };
        /** Segment */
        Segment: {
            /**
             * Beyond Profile M
             * @description Mètres hors sentier au-delà de la pente du profil ; null = sans objet ou inconnu
             */
            beyond_profile_m: number | null;
            /** From Km */
            from_km: number;
            /**
             * Glacier
             * @description null = contours indisponibles
             */
            glacier: boolean | null;
            /**
             * Glacier Years
             * @description Années des contours
             */
            glacier_years?: number[] | null;
            /**
             * Grade
             * @description T1 à T6, K1 à K6, F à ED ; null = cotation inconnue. T1 et T2 peuvent être confondus en T2
             */
            grade: string | null;
            /**
             * Kind
             * @enum {string}
             */
            kind: "trail" | "gpx" | "via_ferrata" | "offtrail";
            /** Length M */
            length_m: number;
            /**
             * Max Slope Deg
             * @description null = pente inconnue ou relief à 30 m
             */
            max_slope_deg: number | null;
            /**
             * Objective Hazards
             * @description Chutes de pierres, crevasses, avalanches : jamais évaluées, sur aucun tronçon
             * @constant
             */
            objective_hazards: "not_assessed";
            /**
             * Observed
             * @description Date de l'observation, null = inconnue ; absent d'un tronçon calculé
             */
            observed?: string | null;
            /**
             * Relief
             * @enum {string}
             */
            relief: "lidar_1m" | "copernicus_30m" | "none";
            /**
             * Relief Edge
             * @description Au bord d'un vide du relief
             */
            relief_edge: boolean;
            /**
             * Snow Day
             * @description Jour de l'image
             */
            snow_day?: string | null;
            /**
             * Snow Likely
             * @description Règle par altitude et par mois, complétée par la neige vue sur l'image
             */
            snow_likely: boolean;
            /**
             * Snow Seen
             * @description Ce que montre l'image ; absent sans date de sortie ni image
             */
            snow_seen?: ("snow" | "bare" | "unknown") | null;
            /**
             * Source
             * @description D'où vient la ligne
             * @enum {string}
             */
            source: "osm" | "library" | "computed" | "provided";
            /** To Km */
            to_km: number;
            trace?: components["schemas"]["Trace"] | null;
        };
        /**
         * SnowImage
         * @description Neige vue par satellite le long du tracé. Ne dit rien de sa hauteur, de sa dureté ni des avalanches.
         */
        SnowImage: {
            /** Bare M */
            bare_m: number;
            /**
             * Days
             * @description Jours des images qui voient une partie du tracé, la plus ancienne d'abord ; vide : aucune
             */
            days: string[];
            /** Snow M */
            snow_m: number;
            /**
             * Unknown M
             * @description Masqué : nuage, ombre, forêt ou hors de l'image
             */
            unknown_m: number;
        };
        /** SteepPassage */
        SteepPassage: {
            /** From Km */
            from_km: number;
            /**
             * Heights M
             * @default []
             */
            heights_m?: (number | null)[];
            /** Length M */
            length_m: number;
            /** Max Deg */
            max_deg: number;
            /** On Trail */
            on_trail: boolean;
            /** To Km */
            to_km: number;
            /** Very Steep */
            very_steep: number[][];
        };
        /** Summit */
        Summit: {
            /** Grades */
            grades: string | null;
            /** Massif */
            massif: string | null;
            /** Route Count */
            route_count: number;
            /** Summit */
            summit: string | null;
        };
        /** SummitList */
        SummitList: {
            /** Count */
            count: number;
            /** Summits */
            summits: components["schemas"]["Summit"][];
        };
        /** Sun */
        Sun: {
            /** Segments */
            segments: components["schemas"]["SunPart"][];
            /** Slot H */
            slot_h: number;
        };
        /** SunPart */
        SunPart: {
            /** At */
            at: number;
            /** From Km */
            from_km: number;
            /** Sun */
            sun: number[];
            /** To Km */
            to_km: number;
        };
        /** TerrainSegment */
        TerrainSegment: {
            /** Created At */
            created_at: string;
            /** Distance M */
            distance_m: number | null;
            /** Dplus M */
            dplus_m: number | null;
            /** End Lat */
            end_lat: number | null;
            /** End Lon */
            end_lon: number | null;
            /** End Name */
            end_name: string | null;
            /**
             * Gpx Path
             * @description Nom de la trace dans la bibliothèque
             */
            gpx_path: string;
            /** Id */
            id: number;
            /** Notes */
            notes: string | null;
            /** Segment Type */
            segment_type: string | null;
            /** Start Lat */
            start_lat: number | null;
            /** Start Lon */
            start_lon: number | null;
            /** Start Name */
            start_name: string | null;
            /** Trail Cost */
            trail_cost: number | null;
        };
        /** TerrainSegmentList */
        TerrainSegmentList: {
            /** Count */
            count: number;
            /** Segments */
            segments: components["schemas"]["TerrainSegment"][];
        };
        /** TooSteep */
        TooSteep: {
            /** Length M */
            length_m: number;
            /** Longest M */
            longest_m: number;
            /** Max Deg */
            max_deg: number;
        };
        /** Trace */
        Trace: {
            /** Added */
            added: string | null;
            /**
             * File
             * @description Nom de la trace dans la bibliothèque
             */
            file: string;
            /**
             * Origin
             * @enum {string}
             */
            origin: "recorded" | "drawn";
        };
        /**
         * Validity
         * @description Sur quoi repose la réponse.
         */
        Validity: {
            /**
             * Conditions
             * @default unknown
             * @enum {string}
             */
            conditions?: "unknown" | "dry" | "snowy";
            /** Date */
            date?: string | null;
            /**
             * Edition
             * @description Version des données ; null = données en ligne
             */
            edition: string | null;
            /** Elevation Source */
            elevation_source: string;
            /** Glaciers */
            glaciers: components["schemas"]["Outlines"][] | null;
            /** Month */
            month: number;
            /** Osm Date */
            osm_date: string | null;
            profile: components["schemas"]["ValidityProfile"] | null;
            relief: components["schemas"]["Relief"] | null;
            /** Snow Rule */
            snow_rule: string;
        };
        /** ValidityProfile */
        ValidityProfile: {
            /**
             * Activity
             * @enum {string}
             */
            activity: "hiking" | "alpinism";
            /**
             * Avoid Glacier
             * @default true
             */
            avoid_glacier?: boolean;
            /** Climbing */
            climbing: boolean;
            /** Glacier */
            glacier: boolean;
            /** Max Grade */
            max_grade: number;
            /**
             * Max Slope Deg
             * @description Pente libre hors sentier choisie ; null : celle du niveau
             */
            max_slope_deg?: number | null;
            /**
             * Max Step M
             * @description Hauteur des ressauts choisie ; null : celle du niveau
             */
            max_step_m?: number | null;
            /**
             * Pace
             * @default 1
             */
            pace?: number;
            /**
             * Stay On Trails
             * @default false
             */
            stay_on_trails?: boolean;
        };
        /** Warning */
        Warning: {
            /** Code */
            code: string;
            /**
             * Layers
             * @default []
             */
            layers?: string[];
            /** Message */
            message: string;
            /**
             * Reasons
             * @default []
             */
            reasons?: string[];
        };
        /** Zone */
        Zone: {
            /** Active */
            active: number;
            /** Cost Multiplier */
            cost_multiplier: number;
            /** Created At */
            created_at: string;
            /** Geojson */
            geojson: {
                [key: string]: unknown;
            };
            /** Id */
            id: number;
            /** Name */
            name: string;
            /** Zone Type */
            zone_type: string;
        };
        /** ZoneCreate */
        ZoneCreate: {
            /**
             * Active
             * @default true
             */
            active?: boolean;
            /**
             * Cost Multiplier
             * @default 100
             */
            cost_multiplier?: number;
            /** Geojson */
            geojson: {
                [key: string]: unknown;
            };
            /** Name */
            name: string;
            /** Zone Type */
            zone_type: string;
        };
        /** ZoneList */
        ZoneList: {
            /** Count */
            count: number;
            /** Zones */
            zones: components["schemas"]["Zone"][];
        };
        /** ZoneUpdate */
        ZoneUpdate: {
            /** Active */
            active?: boolean | null;
            /** Cost Multiplier */
            cost_multiplier?: number | null;
            /** Geojson */
            geojson?: {
                [key: string]: unknown;
            } | null;
            /** Name */
            name?: string | null;
            /** Zone Type */
            zone_type?: string | null;
        };
    };
    responses: never;
    parameters: never;
    requestBodies: never;
    headers: never;
    pathItems: never;
}
export type $defs = Record<string, never>;
export interface operations {
    api_cache_stats_admin_cache_stats_get: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["CacheStats"];
                };
            };
        };
    };
    api_invalidate_cache_admin_invalidate_cache_post: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: {
            content: {
                "application/json": {
                    [key: string]: unknown;
                } | null;
            };
        };
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["CacheCleared"];
                };
            };
            /** @description Demande refusée */
            "4XX": {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Error"];
                };
            };
            /** @description Panne du serveur ou d'une source */
            "5XX": {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Error"];
                };
            };
        };
    };
    api_reload_index_admin_reload_index_post: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["IndexReloaded"];
                };
            };
            /** @description Demande refusée */
            "4XX": {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Error"];
                };
            };
            /** @description Panne du serveur ou d'une source */
            "5XX": {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Error"];
                };
            };
        };
    };
    health_health_get: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Health"];
                };
            };
        };
    };
    api_list_alpine_routes_v1_alpine_routes_get: {
        parameters: {
            query?: {
                massif?: string | null;
                summit?: string | null;
            };
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["AlpineRouteList"];
                };
            };
            /** @description Demande refusée */
            "4XX": {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Error"];
                };
            };
            /** @description Panne du serveur ou d'une source */
            "5XX": {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Error"];
                };
            };
        };
    };
    api_alpine_routes_geojson_v1_alpine_routes_geojson_get: {
        parameters: {
            query?: {
                massif?: string | null;
                summit?: string | null;
            };
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["FeatureCollection"];
                };
            };
            /** @description Demande refusée */
            "4XX": {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Error"];
                };
            };
            /** @description Panne du serveur ou d'une source */
            "5XX": {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Error"];
                };
            };
        };
    };
    api_list_summits_v1_alpine_routes_summits_get: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["SummitList"];
                };
            };
            /** @description Demande refusée */
            "4XX": {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Error"];
                };
            };
            /** @description Panne du serveur ou d'une source */
            "5XX": {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Error"];
                };
            };
        };
    };
    api_get_alpine_route_v1_alpine_routes__route_id__get: {
        parameters: {
            query?: never;
            header?: never;
            path: {
                route_id: number;
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["AlpineRouteDetail"];
                };
            };
            /** @description Demande refusée */
            "4XX": {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Error"];
                };
            };
            /** @description Panne du serveur ou d'une source */
            "5XX": {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Error"];
                };
            };
        };
    };
    api_alpine_route_gpx_v1_alpine_routes__route_id__gpx_get: {
        parameters: {
            query?: never;
            header?: never;
            path: {
                route_id: number;
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Fichier GPX 1.1 */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/gpx+xml": unknown;
                };
            };
            /** @description Demande refusée */
            "4XX": {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Error"];
                };
            };
            /** @description Panne du serveur ou d'une source */
            "5XX": {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Error"];
                };
            };
        };
    };
    calculate_v1_calculate_post: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["RouteRequest"];
            };
        };
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["RouteResult"];
                };
            };
            /** @description Demande refusée */
            "4XX": {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Error"];
                };
            };
            /** @description Panne du serveur ou d'une source */
            "5XX": {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Error"];
                };
            };
        };
    };
    api_evaluate_v1_evaluate_post: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["LineRequest"];
            };
        };
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Evaluation"];
                };
            };
            /** @description Demande refusée */
            "4XX": {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Error"];
                };
            };
            /** @description Panne du serveur ou d'une source */
            "5XX": {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Error"];
                };
            };
        };
    };
    api_export_gpx_v1_export_gpx_post: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["GpxRequest"];
            };
        };
        responses: {
            /** @description Fichier GPX 1.1 */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/gpx+xml": unknown;
                };
            };
            /** @description Demande refusée */
            "4XX": {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Error"];
                };
            };
            /** @description Panne du serveur ou d'une source */
            "5XX": {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Error"];
                };
            };
        };
    };
    api_geocode_v1_geocode_get: {
        parameters: {
            query: {
                q: string;
            };
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["PlaceList"];
                };
            };
            /** @description Demande refusée */
            "4XX": {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Error"];
                };
            };
            /** @description Panne du serveur ou d'une source */
            "5XX": {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Error"];
                };
            };
        };
    };
    api_glaciers_v1_glaciers_get: {
        parameters: {
            query: {
                /** @description xmin,ymin,xmax,ymax en WGS84 */
                bbox: string;
            };
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["FeatureCollection"];
                };
            };
            /** @description Demande refusée */
            "4XX": {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Error"];
                };
            };
            /** @description Panne du serveur ou d'une source */
            "5XX": {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Error"];
                };
            };
        };
    };
    calculate_async_v1_jobs_post: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["RouteRequest"];
            };
        };
        responses: {
            /** @description Successful Response */
            202: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["JobCreated"];
                };
            };
            /** @description Demande refusée */
            "4XX": {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Error"];
                };
            };
            /** @description Panne du serveur ou d'une source */
            "5XX": {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Error"];
                };
            };
        };
    };
    api_job_v1_jobs__job_id__get: {
        parameters: {
            query?: never;
            header?: never;
            path: {
                job_id: string;
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["JobState"];
                };
            };
            /** @description Demande refusée */
            "4XX": {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Error"];
                };
            };
            /** @description Panne du serveur ou d'une source */
            "5XX": {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Error"];
                };
            };
        };
    };
    api_cancel_job_v1_jobs__job_id__delete: {
        parameters: {
            query?: never;
            header?: never;
            path: {
                job_id: string;
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["JobState"];
                };
            };
            /** @description Demande refusée */
            "4XX": {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Error"];
                };
            };
            /** @description Panne du serveur ou d'une source */
            "5XX": {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Error"];
                };
            };
        };
    };
    api_job_events_v1_jobs__job_id__events_get: {
        parameters: {
            query?: never;
            header?: {
                "last-event-id"?: string | null;
            };
            path: {
                job_id: string;
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Un message JobState à chaque changement, puis fin du flux. id = seq */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "text/event-stream": components["schemas"]["JobState"];
                };
            };
            /** @description Demande refusée */
            "4XX": {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Error"];
                };
            };
            /** @description Panne du serveur ou d'une source */
            "5XX": {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Error"];
                };
            };
        };
    };
    api_job_layer_v1_jobs__job_id__layers__kind__get: {
        parameters: {
            query?: never;
            header?: never;
            path: {
                job_id: string;
                kind: string;
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Image du calque, bornes dans les en-têtes X-Bounds-* */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "image/png": unknown;
                };
            };
            /** @description Demande refusée */
            "4XX": {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Error"];
                };
            };
            /** @description Panne du serveur ou d'une source */
            "5XX": {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Error"];
                };
            };
        };
    };
    api_library_geojson_v1_library_geojson_get: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["FeatureCollection"];
                };
            };
            /** @description Demande refusée */
            "4XX": {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Error"];
                };
            };
            /** @description Panne du serveur ou d'une source */
            "5XX": {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Error"];
                };
            };
        };
    };
    api_map_v1_map_get: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["MapFiles"];
                };
            };
            /** @description Demande refusée */
            "4XX": {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Error"];
                };
            };
            /** @description Panne du serveur ou d'une source */
            "5XX": {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Error"];
                };
            };
        };
    };
    api_map_file_v1_map__name__pmtiles_get: {
        parameters: {
            query?: never;
            header?: never;
            path: {
                name: string;
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Archive PMTiles entière */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/vnd.pmtiles": unknown;
                };
            };
            /** @description Morceau demandé par Range */
            206: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/vnd.pmtiles": unknown;
                };
            };
            /** @description Demande refusée */
            "4XX": {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Error"];
                };
            };
            /** @description Panne du serveur ou d'une source */
            "5XX": {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Error"];
                };
            };
        };
    };
    api_list_routes_v1_routes_get: {
        parameters: {
            query?: {
                lon_min?: number | null;
                lat_min?: number | null;
                lon_max?: number | null;
                lat_max?: number | null;
                date_from?: string | null;
                date_to?: string | null;
                min_distance_m?: number | null;
                max_distance_m?: number | null;
                limit?: number;
                offset?: number;
            };
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["RouteList"];
                };
            };
            /** @description Demande refusée */
            "4XX": {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Error"];
                };
            };
            /** @description Panne du serveur ou d'une source */
            "5XX": {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Error"];
                };
            };
        };
    };
    api_get_route_v1_routes__route_id__get: {
        parameters: {
            query?: never;
            header?: never;
            path: {
                route_id: number;
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["RouteDetail"];
                };
            };
            /** @description Demande refusée */
            "4XX": {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Error"];
                };
            };
            /** @description Panne du serveur ou d'une source */
            "5XX": {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Error"];
                };
            };
        };
    };
    api_delete_route_v1_routes__route_id__delete: {
        parameters: {
            query?: never;
            header?: never;
            path: {
                route_id: number;
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Done"];
                };
            };
            /** @description Demande refusée */
            "4XX": {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Error"];
                };
            };
            /** @description Panne du serveur ou d'une source */
            "5XX": {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Error"];
                };
            };
        };
    };
    api_route_gpx_v1_routes__route_id__gpx_get: {
        parameters: {
            query?: never;
            header?: never;
            path: {
                route_id: number;
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Fichier GPX 1.1 */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/gpx+xml": unknown;
                };
            };
            /** @description Demande refusée */
            "4XX": {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Error"];
                };
            };
            /** @description Panne du serveur ou d'une source */
            "5XX": {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Error"];
                };
            };
        };
    };
    api_list_terrain_segments_v1_terrain_segments_get: {
        parameters: {
            query?: {
                segment_type?: string | null;
            };
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["TerrainSegmentList"];
                };
            };
            /** @description Demande refusée */
            "4XX": {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Error"];
                };
            };
            /** @description Panne du serveur ou d'une source */
            "5XX": {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Error"];
                };
            };
        };
    };
    api_terrain_segments_geojson_v1_terrain_segments_geojson_get: {
        parameters: {
            query?: {
                segment_type?: string | null;
            };
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["FeatureCollection"];
                };
            };
            /** @description Demande refusée */
            "4XX": {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Error"];
                };
            };
            /** @description Panne du serveur ou d'une source */
            "5XX": {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Error"];
                };
            };
        };
    };
    api_list_zones_v1_zones_get: {
        parameters: {
            query?: {
                zone_type?: string | null;
                active_only?: boolean;
            };
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ZoneList"];
                };
            };
            /** @description Demande refusée */
            "4XX": {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Error"];
                };
            };
            /** @description Panne du serveur ou d'une source */
            "5XX": {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Error"];
                };
            };
        };
    };
    api_create_zone_v1_zones_post: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["ZoneCreate"];
            };
        };
        responses: {
            /** @description Successful Response */
            201: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Done"];
                };
            };
            /** @description Demande refusée */
            "4XX": {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Error"];
                };
            };
            /** @description Panne du serveur ou d'une source */
            "5XX": {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Error"];
                };
            };
        };
    };
    api_get_zone_v1_zones__zone_id__get: {
        parameters: {
            query?: never;
            header?: never;
            path: {
                zone_id: number;
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Zone"];
                };
            };
            /** @description Demande refusée */
            "4XX": {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Error"];
                };
            };
            /** @description Panne du serveur ou d'une source */
            "5XX": {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Error"];
                };
            };
        };
    };
    api_update_zone_v1_zones__zone_id__put: {
        parameters: {
            query?: never;
            header?: never;
            path: {
                zone_id: number;
            };
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["ZoneUpdate"];
            };
        };
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Done"];
                };
            };
            /** @description Demande refusée */
            "4XX": {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Error"];
                };
            };
            /** @description Panne du serveur ou d'une source */
            "5XX": {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Error"];
                };
            };
        };
    };
    api_delete_zone_v1_zones__zone_id__delete: {
        parameters: {
            query?: never;
            header?: never;
            path: {
                zone_id: number;
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Done"];
                };
            };
            /** @description Demande refusée */
            "4XX": {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Error"];
                };
            };
            /** @description Panne du serveur ou d'une source */
            "5XX": {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Error"];
                };
            };
        };
    };
}
